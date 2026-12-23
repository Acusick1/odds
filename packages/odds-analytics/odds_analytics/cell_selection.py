"""Cell selection: replay every cell of a pre-registered grid on its selection rule's
development blocks and pick the one cell that runs on the sealed holdout, or none, which kills
the idea.

A grid file names its rule by the link in ``selection_rule``; ``RULES`` holds each round's seed
and blocks under that link. Each cell is replayed as one pooled draft over the file's leagues
through ``odds_analytics.candidate_backtest.collect``, so the seal applies.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from odds_core.close import BACKFILL_FOOTBALL_LEAGUES
from odds_core.vocabulary import Source
from odds_lambda.candidate_rules.registry import resolve_rule
from sqlalchemy.ext.asyncio import AsyncSession

from odds_analytics.candidate_backtest import close_sources, collect
from odds_analytics.candidate_report import ScoredBet
from odds_analytics.holdout import (
    FIVE_LEAGUES,
    SELECTION_DIR,
    HoldoutRefused,
    Preregistration,
    Selection,
    load_preregistration,
)
from odds_analytics.holdout_run import pooled_draft
from odds_analytics.retail_ev_metrics import event_clustered_ratio

MIN_BETS = 50
MIN_EVENTS = 30
# A block with fewer bets with a close than this does not need a positive mean EV.
MIN_BLOCK_BETS = 20
INTERVAL_LEVEL = 0.90
RESAMPLES = 10_000
# An idea that bets above this price also reports its power-devig mean EV (#770).
LONGSHOT_PRICE = 4.0


class SelectionRefused(ValueError):
    """A selection that cannot run; nothing was replayed or written."""


@dataclass(frozen=True)
class Segment:
    """Days of some leagues, inclusive."""

    start: date
    end: date
    leagues: tuple[str, ...]


@dataclass(frozen=True)
class Block:
    """Development data judged as one: each segment's days of its leagues."""

    name: str
    segments: tuple[Segment, ...]

    @classmethod
    def span(cls, name: str, start: date, end: date, leagues: tuple[str, ...]) -> Block:
        """A block of the same days in every league."""
        return cls(name, (Segment(start, end, leagues),))

    @property
    def leagues(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(lg for s in self.segments for lg in s.leagues))

    def days(self) -> dict[str, list[tuple[date, date]]]:
        """Each league's day ranges, as ``collect`` takes them."""
        ranges: dict[str, list[tuple[date, date]]] = {}
        for s in self.segments:
            for league in s.leagues:
                ranges.setdefault(league, []).append((s.start, s.end))
        return ranges

    def limited_to(self, leagues: Sequence[str]) -> Block | None:
        """The block over ``leagues`` only, None when it has none of them."""
        segments = tuple(
            Segment(s.start, s.end, kept)
            for s in self.segments
            if (kept := tuple(lg for lg in s.leagues if lg in leagues))
        )
        return Block(self.name, segments) if segments else None


@dataclass(frozen=True)
class SelectionRule:
    """A round's selection rule, the text at ``link``: its bootstrap seed and the development
    blocks of every pool."""

    link: str
    seed: int
    blocks: tuple[Block, ...]

    def development_blocks(self, leagues: Sequence[str]) -> list[Block]:
        """``blocks`` limited to ``leagues``, leaving out a block with none of them."""
        return [kept for b in self.blocks if (kept := b.limited_to(leagues)) is not None]


SIX_LEAGUES = ("soccer_epl", *FIVE_LEAGUES)
FOOTBALL_LEAGUES = (*SIX_LEAGUES, *BACKFILL_FOOTBALL_LEAGUES)

# Football seasons run 1 August to 31 July (ADR-0021, ADR-0024).
ROUND_ONE = SelectionRule(
    "https://github.com/Acusick1/odds/issues/821#issuecomment-6769611091",
    821,
    (
        Block.span("EPL 2022-24", date(2022, 8, 1), date(2024, 7, 31), ("soccer_epl",)),
        Block.span("EPL 2024-26", date(2024, 8, 1), date(2026, 7, 31), ("soccer_epl",)),
        Block.span("five leagues 2024-25", date(2024, 8, 1), date(2025, 7, 31), FIVE_LEAGUES),
    ),
)

# Each pool's blocks avoid its sealed windows (ADR-0029).
ROUND_TWO = SelectionRule(
    "https://github.com/Acusick1/odds/issues/975#issuecomment-7410049481",
    975,
    (
        Block.span("football 2021-24", date(2021, 8, 1), date(2024, 7, 31), FOOTBALL_LEAGUES),
        Block(
            "six leagues 2024-26",
            (
                Segment(date(2024, 8, 1), date(2026, 7, 31), ("soccer_epl",)),
                Segment(date(2024, 8, 1), date(2025, 7, 31), FIVE_LEAGUES),
            ),
        ),
        Block.span(
            "twelve leagues 2024-25",
            date(2024, 8, 1),
            date(2025, 7, 31),
            BACKFILL_FOOTBALL_LEAGUES,
        ),
        Block.span("NBA 2020-23", date(2020, 12, 1), date(2023, 7, 31), ("basketball_nba",)),
        Block.span("NBA 2023-25", date(2023, 8, 1), date(2025, 7, 31), ("basketball_nba",)),
        Block.span("NBA 2026-27", date(2026, 7, 1), date(2026, 12, 3), ("basketball_nba",)),
        Block.span("MLB 2021-22", date(2021, 1, 1), date(2022, 12, 31), ("baseball_mlb",)),
        Block.span("MLB 2023-24", date(2023, 1, 1), date(2024, 12, 31), ("baseball_mlb",)),
        Block.span("MLB 2025", date(2025, 1, 1), date(2025, 12, 31), ("baseball_mlb",)),
    ),
)

RULES: dict[str, SelectionRule] = {rule.link: rule for rule in (ROUND_ONE, ROUND_TWO)}


def rule_of(prereg: Preregistration) -> SelectionRule:
    """The rule the grid file links to, ``SelectionRefused`` for any other link."""
    try:
        return RULES[prereg.selection_rule]
    except KeyError:
        raise SelectionRefused(
            f"{prereg.stem} is selected by {prereg.selection_rule}, which is no round's rule: "
            f"{', '.join(RULES)}"
        ) from None


@dataclass(frozen=True)
class CellReplay:
    """A cell's placed bets per block, in ``blocks`` order and placement order in each."""

    index: int
    cell: dict[str, object]
    blocks: tuple[tuple[Block, tuple[ScoredBet, ...]], ...]


@dataclass(frozen=True)
class BlockScore:
    name: str
    bets: int
    mean_ev: float | None


@dataclass(frozen=True)
class CellScore:
    """A cell scored over its bets with a close: ``lower_bound`` and ``upper_bound`` are the 90%
    interval's, ``power_mean_ev`` the mean EV against the power-devigged close when the idea bets above
    ``LONGSHOT_PRICE``, else None, and ``closes`` the bets counted by the source of their
    close."""

    index: int
    cell: dict[str, object]
    bets: int
    events: int
    blocks: tuple[BlockScore, ...]
    mean_ev: float | None
    lower_bound: float | None
    upper_bound: float | None
    power_mean_ev: float | None
    eligible: bool
    closes: dict[Source, int]


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _evs(bets: Sequence[ScoredBet]) -> list[float]:
    return [b.ev for b in bets if b.ev is not None]


def bootstrap_interval(bets: Sequence[ScoredBet], seed: int) -> tuple[float, float]:
    """The 90% event-clustered percentile bootstrap interval of mean EV over ``bets``, which all
    have a close: ``RESAMPLES`` resamples of the events, in id order, with
    ``numpy.random.default_rng(seed)``, each resample's mean its bets' total EV over their
    count."""
    estimate = event_clustered_ratio(
        np.array([b.event_id for b in bets]),
        np.array([b.ev for b in bets], dtype=float),
        np.ones(len(bets)),
        (INTERVAL_LEVEL,),
        RESAMPLES,
        seed,
    )
    return estimate.intervals[INTERVAL_LEVEL]


def lower_bound(bets: Sequence[ScoredBet], seed: int) -> float:
    """The lower end of ``bootstrap_interval``, the 5% quantile of the resampled means."""
    return bootstrap_interval(bets, seed)[0]


def is_eligible(bets: int, events: int, blocks: Sequence[BlockScore]) -> bool:
    """At least ``MIN_BETS`` bets with a close in ``MIN_EVENTS`` events, and a positive mean EV
    in every block with at least ``MIN_BLOCK_BETS`` of them."""
    return (
        bets >= MIN_BETS
        and events >= MIN_EVENTS
        and all(b.mean_ev is not None and b.mean_ev > 0 for b in blocks if b.bets >= MIN_BLOCK_BETS)
    )


def score_cell(replay: CellReplay, longshots: bool, seed: int) -> CellScore:
    """``replay`` scored over its bets with a close, its interval drawn with ``seed``;
    ``longshots`` reports the power-devig mean EV."""
    blocks: list[BlockScore] = []
    scored: list[ScoredBet] = []
    for block, bets in replay.blocks:
        with_close = [b for b in bets if b.ev is not None]
        scored += with_close
        blocks.append(BlockScore(block.name, len(with_close), _mean(_evs(with_close))))
    events = len({b.event_id for b in scored})
    power = [b.ev_power for b in scored if b.ev_power is not None]
    bounds = bootstrap_interval(scored, seed) if scored else None
    return CellScore(
        index=replay.index,
        cell=replay.cell,
        bets=len(scored),
        events=events,
        blocks=tuple(blocks),
        mean_ev=_mean(_evs(scored)),
        lower_bound=None if bounds is None else bounds[0],
        upper_bound=None if bounds is None else bounds[1],
        power_mean_ev=_mean(power) if longshots and len(power) == len(scored) else None,
        eligible=is_eligible(len(scored), events, blocks),
        closes=close_sources(scored),
    )


def bets_longshots(replays: Sequence[CellReplay]) -> bool:
    """Whether any cell placed a bet above ``LONGSHOT_PRICE``."""
    return any(
        bet.price_decimal > LONGSHOT_PRICE for r in replays for _, bets in r.blocks for bet in bets
    )


def pick(scores: Sequence[CellScore]) -> CellScore | None:
    """The eligible cell with the highest lower bound; ties go to the higher mean EV, then more
    events, then the earlier cell in grid order. None when no cell is eligible."""

    def rank(score: CellScore) -> tuple[float, float, int, int]:
        assert score.lower_bound is not None and score.mean_ev is not None  # noqa: S101
        return (score.lower_bound, score.mean_ev, score.events, -score.index)

    return max((s for s in scores if s.eligible), key=rank, default=None)


@dataclass(frozen=True)
class GridSelection:
    """Every cell's replay and score in grid order under the file's ``rule``, and the picked
    cell, None when the idea is killed on development data."""

    prereg: Preregistration
    grid_sha256: str
    rule: SelectionRule
    replays: tuple[CellReplay, ...]
    scores: tuple[CellScore, ...]
    picked: CellScore | None
    longshots: bool

    @property
    def blocks(self) -> tuple[Block, ...]:
        return tuple(self.rule.development_blocks(self.prereg.leagues))

    @property
    def selection(self) -> Selection | None:
        if self.picked is None:
            return None
        return Selection(
            issue=self.prereg.issue,
            market=self.prereg.market,
            version=self.prereg.version,
            grid_sha256=self.grid_sha256,
            cell=self.picked.cell,
        )


def select_from(
    prereg: Preregistration, grid_sha256: str, replays: Sequence[CellReplay]
) -> GridSelection:
    """Apply the file's rule to the cells' replays, which are in grid order."""
    rule = rule_of(prereg)
    longshots = bets_longshots(replays)
    scores = tuple(score_cell(r, longshots, rule.seed) for r in replays)
    return GridSelection(
        prereg,
        grid_sha256,
        rule,
        tuple(replays),
        scores,
        pick(scores),
        longshots,
    )


def selection_path(prereg: Preregistration, directory: Path) -> Path:
    return directory / SELECTION_DIR / f"{prereg.stem}.yaml"


def load_selectable(
    path: Path, directory: Path, today: date, recheck: bool = False
) -> Preregistration:
    """The grid file at ``path``, after checking that it links to a round's rule, has no
    selection yet (unless ``recheck``, which replays a selection that exists to store it) and
    that every cell resolves as a pooled draft of a registered rule."""
    try:
        prereg = load_preregistration(path, directory)
    except HoldoutRefused as exc:
        raise SelectionRefused(str(exc)) from exc
    rule_of(prereg)
    existing = selection_path(prereg, directory)
    if existing.exists() and not recheck:
        raise SelectionRefused(
            f"{existing} already exists, and a selection is never changed: a new cell is a new "
            "version with a new grid"
        )
    for cell in prereg.candidate_cells():
        try:
            resolve_rule(pooled_draft(prereg, cell, today, "Cell selection"))
        except ValueError as exc:
            raise SelectionRefused(f"{path.name}: cell {cell!r}: {exc}") from exc
    return prereg


async def replay_cells(
    session: AsyncSession, prereg: Preregistration, today: date
) -> list[CellReplay]:
    """Every cell of ``prereg`` replayed as one pooled draft over its leagues on each of its
    rule's development blocks, in grid order. Reads the database only."""
    blocks = rule_of(prereg).development_blocks(prereg.leagues)
    replays: list[CellReplay] = []
    for index, cell in enumerate(prereg.candidate_cells()):
        draft = pooled_draft(prereg, cell, today, "Cell selection")
        per_block = []
        for block in blocks:
            replayed = await collect(session, draft, block.days())
            per_block.append((block, tuple(replayed.bets)))
        replays.append(CellReplay(index, cell, tuple(per_block)))
    return replays


async def select_cell(
    session: AsyncSession, path: Path, directory: Path, today: date, recheck: bool = False
) -> GridSelection:
    """The selection, by the rule it links to, of the grid file at ``path`` (in
    ``directory/preregistrations``).
    Writes nothing; ``write_selection`` writes the picked cell."""
    prereg = load_selectable(path, directory, today, recheck)
    grid_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    return select_from(prereg, grid_sha256, await replay_cells(session, prereg, today))


def check_recorded(result: GridSelection, directory: Path) -> bool:
    """Whether ``directory`` holds the grid's selection, which ``result`` must reproduce:
    ``SelectionRefused`` unless the file names the cell ``result`` picked from the same grid
    file. False when the grid has no selection file yet."""
    path = selection_path(result.prereg, directory)
    if not path.exists():
        return False
    recorded = Selection.model_validate(yaml.safe_load(path.read_text()))
    chosen = result.selection
    if recorded.grid_sha256 != result.grid_sha256 or chosen is None or chosen.cell != recorded.cell:
        raise SelectionRefused(
            f"the replay no longer picks the recorded cell of {path.name}: it picks "
            f"{None if chosen is None else chosen.cell!r}, the file records {recorded.cell!r}"
        )
    return True


def write_selection(selection: Selection, directory: Path) -> Path:
    """Write ``selection`` to ``directory/selections/<stem>.yaml``, refusing to replace one."""
    path = directory / SELECTION_DIR / f"{selection.stem}.yaml"
    path.parent.mkdir(exist_ok=True)
    with path.open("x") as handle:
        yaml.safe_dump(selection.model_dump(mode="json"), handle, sort_keys=False)
    return path
