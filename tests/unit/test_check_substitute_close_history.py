"""Issue 969's rule: the substitute close against FDUK's Pinnacle close, 2021-23 against
2024-25, and the sample of games to buy."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

# Imported as the script imports its sibling, so both share one ``compare_substitute_close``.
import check_substitute_close_history as chk
import compare_substitute_close as cmp
import numpy as np
import pytest
from odds_analytics.holdout import HoldoutRefused
from odds_core.exchange_price import ExchangePrice
from odds_core.market_prices import Outcome
from odds_core.vocabulary import Source, TimeBasis

KICKOFF = datetime(2025, 3, 1, 15, 0, tzinfo=UTC)


def rows(home_pp: list[float], draw_pp: list[float] | None = None) -> np.ndarray:
    """Per-game Δp in pp for home, draw and away; the three sum to zero, as devigged Δp do."""
    draw = draw_pp if draw_pp is not None else spread(len(home_pp), 0.5)
    return np.array([[h, d, -h - d] for h, d in zip(home_pp, draw, strict=True)]).reshape(-1, 3)


def spread(n: int, sd: float, mean: float = 0.0) -> list[float]:
    """``n`` values alternating ``mean ± sd``: a sample with that mean and about that sd."""
    return [mean + (sd if i % 2 else -sd) for i in range(n)]


class TestLeagueTest:
    def test_the_same_spread_in_both_periods_passes(self) -> None:
        result = chk.league_test(rows(spread(100, 1.0)), rows(spread(380, 1.0)))
        assert result["verdict"] == "pass"
        home = result["outcomes"]["home"]
        assert home["sample"]["n"] == 100 and home["baseline"]["n"] == 380
        assert home["sample"]["mean_pp"] == pytest.approx(0.0)
        assert home["sample"]["sd_pp"] == pytest.approx(np.std(spread(100, 1.0), ddof=1))
        low, high = home["diff_ci_pp"]
        assert -0.3 < low < 0 < high < 0.3

    def test_a_shifted_mean_fails_on_the_ci(self) -> None:
        result = chk.league_test(rows(spread(100, 1.0, 1.0)), rows(spread(380, 1.0)))
        assert result["verdict"] == "fail"
        assert result["outcomes"]["home"]["diff_pp"] == pytest.approx(1.0)
        assert result["outcomes"]["home"]["diff_ci_pp"][0] > 0.3
        assert any("home" in r and "CI" in r for r in result["reasons"])

    def test_a_ci_that_straddles_the_bound_does_not_fail(self) -> None:
        # Mean difference 0.3 pp: the CI reaches below 0.3, so it is not wholly outside.
        result = chk.league_test(rows(spread(100, 1.0, 0.3)), rows(spread(380, 1.0)))
        low, high = result["outcomes"]["home"]["diff_ci_pp"]
        assert low < 0.3 < high
        assert result["verdict"] == "pass"

    def test_a_wider_sample_fails_on_the_sd(self) -> None:
        result = chk.league_test(rows(spread(100, 1.6)), rows(spread(380, 1.0)))
        assert result["verdict"] == "fail"
        assert result["outcomes"]["home"]["sd_ratio"] > 1.5
        assert any("home" in r and "sd" in r for r in result["reasons"])

    def test_the_sd_bound_applies_to_any_outcome(self) -> None:
        result = chk.league_test(
            rows(spread(100, 1.0), spread(100, 2.0)), rows(spread(380, 1.0), spread(380, 1.0))
        )
        assert result["verdict"] == "fail"
        assert any(r.startswith("draw") for r in result["reasons"])

    def test_fewer_than_twenty_sample_games_is_untestable(self) -> None:
        result = chk.league_test(rows(spread(19, 5.0, 3.0)), rows(spread(380, 1.0)))
        assert result["verdict"] == "untestable"
        assert result["outcomes"]["home"]["sample"]["n"] == 19
        assert chk.league_test(rows(spread(20, 1.0)), rows(spread(380, 1.0)))["verdict"] == "pass"

    def test_no_baseline_is_untestable(self) -> None:
        assert chk.league_test(rows(spread(100, 1.0)), rows([]))["verdict"] == "untestable"

    def test_the_bootstrap_is_seeded(self) -> None:
        sample = rows(list(np.random.default_rng(1).normal(0.2, 1.0, 100)))
        baseline = rows(list(np.random.default_rng(2).normal(0.0, 1.0, 380)))
        first = chk.league_test(sample, baseline)
        assert first == chk.league_test(sample, baseline)
        assert first != chk.league_test(sample, baseline, seed=1)


def price(fair: tuple[float, float, float]) -> ExchangePrice:
    return ExchangePrice(
        time=KICKOFF,
        source=Source.ODDS_API,
        time_basis=TimeBasis.SOURCE_STAMPED,
        in_play=False,
        fair=dict(zip((Outcome.HOME, Outcome.DRAW, Outcome.AWAY), fair, strict=True)),
        overround=0.01,
    )


def compared(event_id: int, dp_home: float, lead: float) -> cmp.EventComparison:
    return cmp.EventComparison(
        event_id,
        cmp.Status.COMPARED,
        price((0.5, 0.3, 0.2)),
        price((0.5 + dp_home, 0.3, 0.2 - dp_home)),
        lead,
    )


class TestPeriodDeltas:
    def test_keeps_games_whose_substitute_close_is_at_most_six_minutes_before_kickoff(
        self,
    ) -> None:
        found = chk.period_deltas(
            [
                compared(1, 0.01, 4.4),
                compared(2, 0.02, 6),
                compared(3, 0.03, 10),
                cmp.EventComparison(4, cmp.Status.NO_SNAPSHOT, fduk=price((0.5, 0.3, 0.2))),
            ]
        )
        assert found.dp_pp[:, 0] == pytest.approx([1.0, 2.0])
        assert found.dp_pp.sum(axis=1) == pytest.approx([0.0, 0.0])
        assert found.leads == {"4": 1, "6": 1, "10": 1}
        assert found.counts["compared"] == 3 and found.counts["kept"] == 2


class TestSampleGrid:
    @pytest.mark.parametrize(
        ("kickoff", "eligible"),
        [
            (datetime(2022, 9, 17, 14, 0, tzinfo=UTC), True),
            (datetime(2022, 9, 17, 18, 30, tzinfo=UTC), True),
            (datetime(2022, 9, 17, 14, 15, tzinfo=UTC), False),
            (datetime(2022, 9, 17, 19, 45, tzinfo=UTC), False),
            (datetime(2022, 9, 18, 14, 15, tzinfo=UTC), True),
            (datetime(2023, 2, 4, 19, 45, tzinfo=UTC), True),
        ],
    )
    def test_before_the_grid_switch_only_whole_ten_minute_kickoffs(
        self, kickoff: datetime, eligible: bool
    ) -> None:
        assert chk.on_sample_grid(kickoff) is eligible


class TestSampleEvents:
    EVENTS = [
        (i, datetime(2021, 8, 1, 14, 0, tzinfo=UTC) + timedelta(days=i, minutes=15 * (i % 4)))
        for i in range(1, 401)
    ]

    def test_a_seeded_uniform_sample_of_eligible_games(self) -> None:
        picked = chk.sample_events(self.EVENTS, 100, 969)
        eligible = {i for i, k in self.EVENTS if chk.on_sample_grid(k)}
        assert len(picked) == 100 == len(set(picked))
        assert set(picked) <= eligible
        assert picked == sorted(picked)
        assert picked == chk.sample_events(list(reversed(self.EVENTS)), 100, 969)
        assert picked != chk.sample_events(self.EVENTS, 100, 1)

    def test_a_league_with_fewer_eligible_games_gives_them_all(self) -> None:
        few = self.EVENTS[:10]
        expected = [i for i, k in few if chk.on_sample_grid(k)]
        assert chk.sample_events(few, 100, 969) == expected

    def test_greece_is_sampled_from_2023_02_10(self) -> None:
        assert chk.sample_window("soccer_greece_super_league") == (
            date(2023, 2, 10),
            date(2023, 7, 1),
        )
        assert chk.sample_window("soccer_epl") == (date(2021, 7, 1), date(2023, 7, 1))


class TestReport:
    def test_render_lists_each_league_with_its_verdict_and_is_json(self) -> None:
        league = chk.league_report(
            "soccer_epl",
            chk.period_deltas([compared(i, 0.01 * (i % 2), 4) for i in range(30)]),
            chk.period_deltas([compared(i, 0.01 * (i % 2), 4) for i in range(60)]),
        )
        json.dumps(league)
        text = chk.render([league])
        for expected in ("soccer_epl", "PASS", "home", "draw", "away", "lead"):
            assert expected in text


class _NoSession:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"the database was read ({name})")


class TestSeal:
    async def test_a_period_touching_the_holdout_is_refused_before_any_read(self) -> None:
        sealed = chk.Period("sealed", date(2025, 8, 1), date(2026, 7, 1))
        with pytest.raises(HoldoutRefused):
            await chk.load_period(_NoSession(), "soccer_spain_la_liga", sealed)  # type: ignore[arg-type]
