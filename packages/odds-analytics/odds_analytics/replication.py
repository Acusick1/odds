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
from odds_analytics.cell_selection import ROUND_ONE, Block, bootstrap_interval
from odds_analytics.holdout import FIVE_LEAGUES

# The leagues whose 2021-23 close failed issue 969's check, so their 2021-23 seasons were not bought.
CLOSE_CHECK_FAILED: tuple[str, ...] = (
    "soccer_germany_bundesliga2",
    "soccer_italy_serie_b",
    "soccer_france_ligue_two",
)
# The league issue 969's check could not test for 2021-23, bought and flagged: its own block
# keeps its untested close apart from the trusted ones.
CLOSE_CHECK_UNTESTABLE: tuple[str, ...] = ("soccer_greece_super_league",)

# Seasons run 1 August to 31 July. Every block is outside round 1's development blocks
# (``odds_analytics.cell_selection.ROUND_ONE``) and the sealed holdout
# (``odds_analytics.holdout.holdout_windows``).
REPLICATION_BLOCKS: tuple[Block, ...] = (
    Block.span("EPL 2021-22", date(2021, 8, 1), date(2022, 7, 31), ("soccer_epl",)),
    Block.span("five leagues 2021-22", date(2021, 8, 1), date(2022, 7, 31), FIVE_LEAGUES),
    Block.span("five leagues 2022-24", date(2022, 8, 1), date(2024, 7, 31), FIVE_LEAGUES),
    Block.span(
        "twelve leagues 2021-23",
        date(2021, 8, 1),
        date(2023, 7, 31),
        tuple(
            lg
            for lg in BACKFILL_FOOTBALL_LEAGUES
            if lg not in (*CLOSE_CHECK_FAILED, *CLOSE_CHECK_UNTESTABLE)
        ),
    ),
    Block.span(
        "Greek Super League 2021-23, close untested",
        date(2021, 8, 1),
        date(2023, 7, 31),
        CLOSE_CHECK_UNTESTABLE,
    ),
    Block.span(
        "twelve leagues 2023-25", date(2023, 8, 1), date(2025, 7, 31), BACKFILL_FOOTBALL_LEAGUES
    ),
)


@dataclass(frozen=True)
class Score:
    """Bets scored over those with a close: ``interval`` is the 90% event-clustered interval
    of the mean EV (``odds_analytics.cell_selection.bootstrap_interval`` with round 1's seed),
    None without bets."""

    placed: int
    bets: int
    events: int
    mean_ev: float | None
    interval: tuple[float, float] | None
    closes: dict[Source, int]


def score(placed: Sequence[ScoredBet]) -> Score:
    with_close = [b for b in placed if b.ev is not None]
    evs = [b.ev for b in with_close if b.ev is not None]
    return Score(
        placed=len(placed),
        bets=len(with_close),
        events=len({b.event_id for b in with_close}),
        mean_ev=sum(evs) / len(evs) if evs else None,
        interval=bootstrap_interval(with_close, ROUND_ONE.seed) if with_close else None,
        closes=close_sources(with_close),
    )


@dataclass(frozen=True)
class BlockReplication:
    block: Block
    placed: tuple[ScoredBet, ...]
    score: Score


@dataclass(frozen=True)
class Replication:
    """A candidate's bets and score per block, in the order of the blocks replayed."""

    candidate: RuleCandidate
    blocks: tuple[BlockReplication, ...]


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
    """Replay ``candidate`` on each block's leagues and days and score each block.
    Reads the database only."""
    replicated: list[BlockReplication] = []
    for block in blocks:
        replayed = await collect(
            session,
            block_draft(candidate, block),
            block.days(),
        )
        placed = tuple(replayed.bets)
        replicated.append(BlockReplication(block, placed, score(placed)))
    return Replication(candidate, tuple(replicated))
