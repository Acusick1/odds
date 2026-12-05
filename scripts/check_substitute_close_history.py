"""Check the substitute close on 2021-23 against FDUK's Pinnacle close, under issue 969's rule.

Read-only. Per football league, compares the substitute close (the Odds API's ``betfair_exchange``
back prices in the latest historical snapshot at most 10 minutes before kick-off) with FDUK's
Pinnacle close, in the sample period (2021-07-01 to 2023-07-01) and the baseline period
(2024-07-01 to 2025-07-01), keeping only games whose substitute close is at most 6 minutes before
kick-off. Per outcome, ``dp = p_substitute - p_pinnacle``. A league fails when, for any outcome,
the 95% bootstrap CI of (sample mean dp - baseline mean dp) lies wholly outside +-0.3 pp, or the
sample sd exceeds 1.5x the baseline sd; it is untestable with fewer than 20 sample games.

With ``--sample-events N --seed S --out F``, writes instead a seeded uniform sample of N FINAL
event ids of one league's sample period, one per line, the events file of issue 973. Spends no
Odds API units.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from compare_substitute_close import MARKET, EventComparison, Status, load_comparisons
from odds_analytics.holdout import require_clear
from odds_core.close import FDUK_CLOSE, SUBSTITUTE_CLOSE_AGE, FallbackSpec
from odds_core.database import async_session_maker
from odds_core.league_teams import LEAGUE_TEAMS
from odds_core.market_prices import market_outcomes
from odds_core.models import Event, EventStatus
from odds_core.utils import is_three_way_sport
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

FOOTBALL_LEAGUES: tuple[str, ...] = tuple(s for s in LEAGUE_TEAMS if is_three_way_sport(s))

# FDUK's Pinnacle closing prices (PSCH/PSCD/PSCA), stored on the same snapshot as its Betfair close.
PINNACLE_CLOSE = FallbackSpec(
    FDUK_CLOSE.source,
    "pinnacle",
    FDUK_CLOSE.side,
    FDUK_CLOSE.time_basis,
    windowed=False,
    book_side=None,
    arrives_after=FDUK_CLOSE.arrives_after,
)


@dataclass(frozen=True)
class Period:
    """Kick-offs from ``start`` up to, not including, ``end`` (UTC days)."""

    name: str
    start: date
    end: date


SAMPLE = Period("2021-23", date(2021, 7, 1), date(2023, 7, 1))
BASELINE = Period("2024-25", date(2024, 7, 1), date(2025, 7, 1))
# The Odds API's Greek coverage of the sample period starts here.
SAMPLE_STARTS: dict[str, date] = {"soccer_greece_super_league": date(2023, 2, 10)}

# Issue 969's pre-set rule, fixed before any sample was bought.
MAX_LEAD = timedelta(minutes=6)
EQUIVALENCE_PP = 0.3
MAX_SD_RATIO = 1.5
MIN_SAMPLE_GAMES = 20
RESAMPLES = 10_000
SEED = 969
# Before this day the historical grid is 10 minutes, so a kick-off at :15 or :45 has its
# substitute close 10 minutes out.
GRID_SWITCH = date(2022, 9, 18)


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNTESTABLE = "untestable"


@dataclass(frozen=True)
class PeriodDeltas:
    """One period's kept games' dp in pp (one row per game, one column per outcome), the lead
    of every compared game's substitute close in whole minutes, and the match counts."""

    dp_pp: np.ndarray
    leads: dict[str, int]
    counts: dict[str, int]


def period_deltas(comparisons: Sequence[EventComparison]) -> PeriodDeltas:
    outcomes = market_outcomes(MARKET)
    compared = [c for c in comparisons if c.status is Status.COMPARED]
    kept = [
        c
        for c in compared
        if c.age_minutes is not None and c.age_minutes <= MAX_LEAD.total_seconds() / 60
    ]
    dp = np.array(
        [
            [(c.oddsapi.fair[o] - c.fduk.fair[o]) * 100 for o in outcomes]
            for c in kept
            if c.oddsapi is not None and c.fduk is not None
        ]
    ).reshape(-1, len(outcomes))
    leads = Counter(round(c.age_minutes) for c in compared if c.age_minutes is not None)
    statuses = Counter(c.status for c in comparisons)
    return PeriodDeltas(
        dp,
        {str(m): leads[m] for m in sorted(leads)},
        {
            "final_events": len(comparisons),
            **{s.value: statuses[s] for s in Status if s is not Status.COMPARED},
            "compared": len(compared),
            "kept": len(kept),
        },
    )


def _summary(values: np.ndarray) -> dict[str, Any]:
    n = len(values)
    return {
        "n": n,
        "mean_pp": float(values.mean()) if n else None,
        "sd_pp": float(values.std(ddof=1)) if n > 1 else None,
    }


def league_test(
    sample: np.ndarray, baseline: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED
) -> dict[str, Any]:
    """Issue 969's verdict on one league from its two periods' dp rows (games by outcomes, pp).

    The CI is the 2.5th and 97.5th percentiles of the difference of means over ``resamples``
    resamples of games within each period; one draw of games serves every outcome."""
    outcomes = market_outcomes(MARKET)
    result: dict[str, Any] = {"outcomes": {}, "reasons": []}
    n_sample, n_baseline = len(sample), len(baseline)
    testable = n_sample >= MIN_SAMPLE_GAMES and n_baseline >= 2
    if testable:
        rng = np.random.default_rng(seed)
        sample_draws = rng.integers(0, n_sample, size=(resamples, n_sample))
        baseline_draws = rng.integers(0, n_baseline, size=(resamples, n_baseline))
    for i, outcome in enumerate(outcomes):
        row: dict[str, Any] = {
            "sample": _summary(sample[:, i]),
            "baseline": _summary(baseline[:, i]),
        }
        result["outcomes"][outcome.value] = row
        if not testable:
            continue
        row["diff_pp"] = float(sample[:, i].mean() - baseline[:, i].mean())
        diffs = sample[sample_draws, i].mean(axis=1) - baseline[baseline_draws, i].mean(axis=1)
        low, high = (float(x) for x in np.percentile(diffs, [2.5, 97.5]))
        row["diff_ci_pp"] = [low, high]
        with np.errstate(divide="ignore", invalid="ignore"):
            row["sd_ratio"] = float(
                np.float64(row["sample"]["sd_pp"]) / np.float64(row["baseline"]["sd_pp"])
            )
        if low > EQUIVALENCE_PP or high < -EQUIVALENCE_PP:
            result["reasons"].append(
                f"{outcome.value}: CI [{low:+.2f}, {high:+.2f}] pp outside ±{EQUIVALENCE_PP}"
            )
        if row["sd_ratio"] > MAX_SD_RATIO:
            result["reasons"].append(
                f"{outcome.value}: sd ratio {row['sd_ratio']:.2f} over {MAX_SD_RATIO}"
            )
    if not testable:
        result["verdict"] = Verdict.UNTESTABLE.value
        result["reasons"].append(
            f"{n_sample} sample games (needs {MIN_SAMPLE_GAMES}), {n_baseline} baseline games"
        )
    else:
        result["verdict"] = (Verdict.FAIL if result["reasons"] else Verdict.PASS).value
    return result


def league_report(sport: str, sample: PeriodDeltas, baseline: PeriodDeltas) -> dict[str, Any]:
    return {
        "sport": sport,
        **league_test(sample.dp_pp, baseline.dp_pp),
        "periods": {
            SAMPLE.name: {"matches": sample.counts, "lead_minutes": sample.leads},
            BASELINE.name: {"matches": baseline.counts, "lead_minutes": baseline.leads},
        },
    }


def _fmt(value: float | None, spec: str = "+.2f") -> str:
    return "-" if value is None else format(value, spec)


def render(leagues: Sequence[dict[str, Any]]) -> str:
    lines = [
        f"Rule: fail if any outcome's 95% CI of ({SAMPLE.name} − {BASELINE.name}) mean dp lies "
        f"outside ±{EQUIVALENCE_PP} pp or its sd ratio exceeds {MAX_SD_RATIO}; untestable under "
        f"{MIN_SAMPLE_GAMES} sample games. Substitute close at most "
        f"{MAX_LEAD.total_seconds() / 60:g} minutes before kick-off.",
    ]
    for league in leagues:
        lines += ["", f"{league['sport']}: {league['verdict'].upper()}"]
        lines += [f"  {r}" for r in league["reasons"]]
        lines.append(
            f"  {'outcome':<8}{'n':>5}{'mean':>8}{'sd':>7}{'n base':>8}{'mean':>8}{'sd':>7}"
            f"{'diff':>8}{'CI':>18}{'sd ratio':>10}"
        )
        for outcome, row in league["outcomes"].items():
            s, b = row["sample"], row["baseline"]
            ci = row.get("diff_ci_pp")
            ci_text = "-" if ci is None else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
            lines.append(
                f"  {outcome:<8}{s['n']:>5}{_fmt(s['mean_pp']):>8}{_fmt(s['sd_pp'], '.2f'):>7}"
                f"{b['n']:>8}{_fmt(b['mean_pp']):>8}{_fmt(b['sd_pp'], '.2f'):>7}"
                f"{_fmt(row.get('diff_pp')):>8}{ci_text:>18}"
                f"{_fmt(row.get('sd_ratio'), '.2f'):>10}"
            )
        for name, period in league["periods"].items():
            matches = ", ".join(f"{k} {v}" for k, v in period["matches"].items())
            leads = ", ".join(f"{m}m {n}" for m, n in period["lead_minutes"].items()) or "none"
            lines.append(f"  {name}: {matches}; lead {leads}")
    return "\n".join(lines)


async def load_period(session: AsyncSession, sport: str, period: Period) -> PeriodDeltas:
    """The period's dp against FDUK's Pinnacle close. Raises ``HoldoutRefused`` before any read
    when the period touches the sealed holdout."""
    last_day = period.end - timedelta(days=1)
    require_clear(sport, period.start, last_day)
    comparisons = await load_comparisons(
        session, sport, period.start, last_day, SUBSTITUTE_CLOSE_AGE, PINNACLE_CLOSE
    )
    return period_deltas(comparisons)


def on_sample_grid(kickoff: datetime) -> bool:
    """Whether the snapshot about 5 minutes before ``kickoff`` exists: before ``GRID_SWITCH``
    only for kick-offs on whole 10 minutes."""
    utc = kickoff.astimezone(UTC)
    return utc.date() >= GRID_SWITCH or (utc.minute % 10 == 0 and utc.second == 0)


def sample_window(sport: str) -> tuple[date, date]:
    """The sample period's first day and the day after its last, for ``sport``."""
    return SAMPLE_STARTS.get(sport, SAMPLE.start), SAMPLE.end


def sample_events(events: Sequence[tuple[int, datetime]], n: int, seed: int) -> list[int]:
    """A seeded uniform sample of ``n`` of the ``(event id, kick-off)`` pairs that are
    ``on_sample_grid`` (all of them when fewer), as sorted ids."""
    eligible = sorted(event_id for event_id, kickoff in events if on_sample_grid(kickoff))
    if len(eligible) <= n:
        return eligible
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(eligible, size=n, replace=False))


async def load_sample_events(session: AsyncSession, sport: str, n: int, seed: int) -> list[int]:
    start, end = sample_window(sport)
    require_clear(sport, start, end - timedelta(days=1))
    found = await session.execute(
        select(col(Event.id), col(Event.commence_time)).where(
            col(Event.sport_key) == sport,
            col(Event.status) == EventStatus.FINAL,
            col(Event.commence_time) >= datetime.combine(start, time.min, tzinfo=UTC),
            col(Event.commence_time) < datetime.combine(end, time.min, tzinfo=UTC),
        )
    )
    return sample_events([(event_id, kickoff) for event_id, kickoff in found.all()], n, seed)


async def run(args: argparse.Namespace) -> list[dict[str, Any]] | list[int]:
    async with async_session_maker() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        if args.sample_events is not None:
            return await load_sample_events(session, args.sport[0], args.sample_events, args.seed)
        return [
            league_report(
                sport,
                await load_period(session, sport, SAMPLE),
                await load_period(session, sport, BASELINE),
            )
            for sport in args.sport
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sport",
        action="append",
        choices=FOOTBALL_LEAGUES,
        help="a league to check (repeatable); every football league without it",
    )
    parser.add_argument("--json", type=Path, default=None, help="write the report here")
    parser.add_argument(
        "--sample-events",
        type=int,
        default=None,
        metavar="N",
        help="write N sample event ids of one --sport to --out instead of checking",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="seed of --sample-events")
    parser.add_argument("--out", type=Path, default=None, help="file of --sample-events ids")
    args = parser.parse_args()
    if args.sample_events is not None and (
        args.out is None or args.sport is None or len(args.sport) != 1
    ):
        parser.error("--sample-events needs one --sport and --out")
    if args.sample_events is not None and args.json is not None:
        parser.error("--sample-events writes no report, so takes no --json")
    args.sport = args.sport or list(FOOTBALL_LEAGUES)

    result = asyncio.run(run(args))
    if args.sample_events is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(f"{event_id}\n" for event_id in result))
        print(f"{len(result)} event ids written to {args.out}", file=sys.stderr)
        return
    print(render(result))  # type: ignore[arg-type]
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
