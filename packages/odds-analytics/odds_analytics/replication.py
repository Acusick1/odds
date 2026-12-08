"""Replicate a registered candidate on development data its cell selection never saw (#972).

Each block is replayed with ``odds_analytics.candidate_backtest.collect``, so the seal applies,
and scored as the cell selection scores a cell. The result is for information only: it never
kills or promotes a candidate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from odds_core.candidates import RuleCandidate
from odds_core.close import BACKFILL_FOOTBALL_LEAGUES
from odds_core.vocabulary import Source
from sqlalchemy.ext.asyncio import AsyncSession

from odds_analytics.candidate_backtest import close_sources, collect
from odds_analytics.candidate_report import ScoredBet
from odds_analytics.cell_selection import Block, bootstrap_interval
from odds_analytics.holdout import FIVE_LEAGUES

# The leagues issue 969's check failed for 2021-23, which were not bought for those seasons.
CLOSE_CHECK_FAILED: tuple[str, ...] = (
    "soccer_germany_bundesliga2",
    "soccer_italy_serie_b",
    "soccer_france_ligue_two",
)
# The league issue 969's check could not test for 2021-23, bought and flagged: its own block
# keeps its untested close apart from the trusted ones.
CLOSE_CHECK_UNTESTABLE: tuple[str, ...] = ("soccer_greece_super_league",)

# Seasons run 1 August to 31 July. Every block is outside the development blocks the cell
# selection replayed (``odds_analytics.cell_selection.DEVELOPMENT_BLOCKS``) and the sealed
# holdout (``odds_analytics.holdout.holdout_windows``).
REPLICATION_BLOCKS: tuple[Block, ...] = (
    Block("EPL 2021-22", date(2021, 8, 1), date(2022, 7, 31), ("soccer_epl",)),
    Block("five leagues 2021-22", date(2021, 8, 1), date(2022, 7, 31), FIVE_LEAGUES),
    Block("five leagues 2022-24", date(2022, 8, 1), date(2024, 7, 31), FIVE_LEAGUES),
    Block(
        "twelve leagues 2021-23",
        date(2021, 8, 1),
        date(2023, 7, 31),
        tuple(
            lg
            for lg in BACKFILL_FOOTBALL_LEAGUES
            if lg not in (*CLOSE_CHECK_FAILED, *CLOSE_CHECK_UNTESTABLE)
        ),
    ),
    Block(
        "Greek Super League 2021-23, close untested",
        date(2021, 8, 1),
        date(2023, 7, 31),
        CLOSE_CHECK_UNTESTABLE,
    ),
    Block("twelve leagues 2023-25", date(2023, 8, 1), date(2025, 7, 31), BACKFILL_FOOTBALL_LEAGUES),
)
POOLED = "all blocks"


@dataclass(frozen=True)
class Score:
    """Bets scored over those with a close: ``interval`` is the 90% event-clustered interval
    of the mean EV (``odds_analytics.cell_selection.bootstrap_interval``), None without bets."""

    name: str
    placed: int
    bets: int
    events: int
    mean_ev: float | None
    interval: tuple[float, float] | None
    closes: dict[Source, int]


def score(name: str, placed: Sequence[ScoredBet]) -> Score:
    with_close = [b for b in placed if b.ev is not None]
    evs = [b.ev for b in with_close if b.ev is not None]
    return Score(
        name=name,
        placed=len(placed),
        bets=len(with_close),
        events=len({b.event_id for b in with_close}),
        mean_ev=sum(evs) / len(evs) if evs else None,
        interval=bootstrap_interval(with_close) if with_close else None,
        closes=close_sources(with_close),
    )


@dataclass(frozen=True)
class Replication:
    """A candidate's bets and score per block, in ``REPLICATION_BLOCKS`` order, and pooled."""

    candidate: RuleCandidate
    blocks: tuple[tuple[Block, tuple[ScoredBet, ...]], ...]
    scores: tuple[Score, ...]
    pooled: Score


def block_draft(candidate: RuleCandidate, block: Block) -> RuleCandidate:
    """``candidate`` with ``block``'s leagues added, so a rule that reads the kick-offs of
    every league it bets in still reads its own leagues' alongside the block's."""
    added = [league for league in block.leagues if league not in candidate.leagues]
    return candidate.model_copy(update={"leagues": [*candidate.leagues, *added]})


async def replicate(
    session: AsyncSession,
    candidate: RuleCandidate,
    blocks: Sequence[Block] = REPLICATION_BLOCKS,
) -> Replication:
    """Replay ``candidate`` on each block's leagues and days and score each block and the
    blocks pooled. Reads the database only."""
    per_block: list[tuple[Block, tuple[ScoredBet, ...]]] = []
    for block in blocks:
        replayed = await collect(
            session,
            block_draft(candidate, block),
            {league: [(block.start, block.end)] for league in block.leagues},
        )
        per_block.append((block, tuple(replayed.bets)))
    return Replication(
        candidate,
        tuple(per_block),
        tuple(score(block.name, bets) for block, bets in per_block),
        score(POOLED, [bet for _, bets in per_block for bet in bets]),
    )
