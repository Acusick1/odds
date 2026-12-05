"""The replay backtest: as-of-t state, final kick-off, twins, coverage and shared scoring."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from odds_analytics.candidate_backtest import BacktestResult, HashStatus, collect, replay
from odds_analytics.candidate_report import (
    DecisionStart,
    candidate_report,
    family_size_at,
    family_starts,
    load_decision_starts,
)
from odds_core.bet_models import Bet, BetResult, CandidateDecision
from odds_core.bookmakers import BOOK_SETS, BookSet
from odds_core.candidates import RuleCandidate
from odds_core.models import Event, EventStatus
from odds_core.vocabulary import Source, TimeBasis
from odds_lambda.candidate_rules.pinning import rule_sha256
from odds_lambda.storage.shaped_snapshots import SnapshotShape, store_shaped_snapshot

from tests.test_helpers import (
    betfair_exchange_bookmaker,
    make_epl_event,
    make_nba_event,
    make_tagged_snapshot,
    polymarket_bookmaker,
    store_tagged,
    three_way_bookmaker,
    totals_book,
)

pytestmark = pytest.mark.integration

N_BOOT = 200
NOW = datetime(2026, 9, 1, tzinfo=UTC)
KICKOFF = datetime(2026, 4, 10, 15, 0, tzinfo=UTC)
# 60 minutes before kick-off.
T = KICKOFF - timedelta(minutes=60)
# Exchange fair (0.5, 0.25, 0.25) against a retail home price of 2.2: EV +10%.
EXCHANGE = (2.0, 4.0, 4.0)
RETAIL = (2.2, 3.0, 3.0)


def candidate(**overrides: Any) -> RuleCandidate:
    fields: dict[str, Any] = {
        "name": "gap",
        "description": "d",
        "kind": "rule",
        "books": "uk_retail",
        "market": "1x2",
        "leagues": ["soccer_epl"],
        "version": 1,
        "issue": 626,
        "start_date": "2026-01-01",
        "status": "active",
        "rule": "exchange_gap",
        "rule_sha256": rule_sha256("exchange_gap"),
        "params": {"threshold": 0.02, "minutes_before_kickoff": [60], "max_input_age_minutes": 10},
        **overrides,
    }
    return RuleCandidate.model_validate(fields)


POLYMARKET = (0.5, 0.25, 0.25)


def polymarket_candidate() -> RuleCandidate:
    return candidate(rule="polymarket_gap", rule_sha256=rule_sha256("polymarket_gap"))


async def add_polymarket(session: Any, event_id: int, kickoff: datetime = KICKOFF) -> None:
    """A Polymarket snapshot of the event's 1x2 mids 5 minutes before the decision."""
    await store_tagged(
        session,
        make_tagged_snapshot(
            event_id,
            kickoff - timedelta(minutes=65),
            [polymarket_bookmaker(POLYMARKET)],
            "polymarket",
        ),
    )
    await session.commit()


def betfair(prices: tuple[float, float, float], **teams: str) -> dict[str, Any]:
    return betfair_exchange_bookmaker(prices, **teams)


async def add_event(
    session: Any,
    event_id: int,
    kickoff: datetime = KICKOFF,
    *,
    retail: tuple[float, float, float] | None = RETAIL,
    exchange: tuple[float, float, float] | None = EXCHANGE,
    close: tuple[float, float, float] | None = EXCHANGE,
    snapshot_offset: timedelta = timedelta(0),
    scores: tuple[int, int] | None = (2, 1),
    sport: str = "soccer_epl",
    **fields: Any,
) -> None:
    """An event with an OddsPortal snapshot of its retail and exchange prices 5 minutes before
    the decision, and a Betfair close."""
    t = kickoff - timedelta(minutes=60)
    event = make_epl_event(
        event_id,
        kickoff,
        status=EventStatus.FINAL if scores else EventStatus.SCHEDULED,
        home_score=scores[0] if scores else None,
        away_score=scores[1] if scores else None,
        **fields,
    )
    event.sport_key = sport
    session.add(event)
    teams = {"home_team": event.home_team, "away_team": event.away_team}
    books = [
        *([three_way_bookmaker("bet365", retail, **teams)] if retail is not None else []),
        *([betfair(exchange, **teams)] if exchange is not None else []),
    ]
    if books:
        await store_tagged(
            session,
            make_tagged_snapshot(
                event_id, t - timedelta(minutes=5) + snapshot_offset, books, "oddsportal_live"
            ),
        )
    if close is not None:
        await store_tagged(
            session,
            make_tagged_snapshot(
                event_id, kickoff - timedelta(minutes=2), [betfair(close, **teams)], "betfair_api"
            ),
        )
    await session.commit()


async def run(session: Any, cand: RuleCandidate | None = None, **kwargs: Any):
    return await replay(
        session,
        cand or candidate(),
        date(2026, 4, 1),
        date(2026, 4, 30),
        1,
        now=NOW,
        n_boot=N_BOOT,
        **kwargs,
    )


class TestReplay:
    async def test_bets_are_scored_at_the_price_taken_against_the_close(
        self, pglite_async_session
    ) -> None:
        await add_event(pglite_async_session, 1, close=(2.5, 3.6, 3.6))

        result = await run(pglite_async_session)

        [stats] = [result.summary]
        assert stats.settled_bets == 1 and stats.bets_with_close == 1
        # Home won 2-1 at 2.2 for a unit stake.
        assert stats.pnl == pytest.approx(1.2)

    async def test_only_snapshots_stamped_at_or_before_the_decision_time_count(
        self, pglite_async_session
    ) -> None:
        await add_event(pglite_async_session, 3, snapshot_offset=timedelta(minutes=20))

        result = await run(pglite_async_session)

        assert (result.coverage.with_retail, result.coverage.bets) == (0, 0)

    async def test_decision_time_uses_the_events_final_kickoff(self, pglite_async_session) -> None:
        # A snapshot 30 minutes before the 15:00 kick-off is invisible at 14:00 but would be
        # visible had the event been decided 60 minutes before 15:30.
        await add_event(pglite_async_session, 4, snapshot_offset=timedelta(minutes=30))
        later = candidate(
            params={"threshold": 0.02, "minutes_before_kickoff": [30], "max_input_age_minutes": 10}
        )

        assert (await run(pglite_async_session, later)).coverage.bets == 1
        assert (await run(pglite_async_session)).coverage.bets == 0

    async def test_each_decision_time_is_decided_and_an_outcome_is_bet_once(
        self, pglite_async_session
    ) -> None:
        await add_event(pglite_async_session, 1)
        # Inputs at both decision times, each with the home edge.
        await store_tagged(
            pglite_async_session,
            make_tagged_snapshot(
                1,
                KICKOFF - timedelta(minutes=95),
                [three_way_bookmaker("bet365", RETAIL), betfair(EXCHANGE)],
                "oddsportal_live",
            ),
        )
        await pglite_async_session.commit()
        two_times = candidate(
            params={
                "threshold": 0.02,
                "minutes_before_kickoff": [60, 90],
                "max_input_age_minutes": 10,
            }
        )

        coverage = (await run(pglite_async_session, two_times)).coverage

        assert (coverage.events, coverage.decisions, coverage.with_input) == (1, 2, 2)
        assert (coverage.with_bet, coverage.bets) == (1, 1)

    async def test_events_outside_the_range_or_not_final_are_excluded(
        self, pglite_async_session
    ) -> None:
        await add_event(pglite_async_session, 5, datetime(2026, 3, 31, 23, 0, tzinfo=UTC))
        await add_event(pglite_async_session, 20, datetime(2026, 4, 30, 23, 0, tzinfo=UTC))
        await add_event(pglite_async_session, 21, scores=None)

        result = await run(pglite_async_session)

        assert result.coverage.events == 1

    async def test_coverage_counts_each_stage(self, pglite_async_session) -> None:
        day = timedelta(days=1)
        await add_event(pglite_async_session, 6, KICKOFF)
        await add_event(pglite_async_session, 22, KICKOFF + day, exchange=None)
        await add_event(pglite_async_session, 23, KICKOFF + 2 * day, retail=(1.9, 3.0, 3.0))
        await add_event(pglite_async_session, 24, KICKOFF + 3 * day, retail=None, exchange=None)
        await add_event(
            pglite_async_session, 25, KICKOFF + 4 * day, snapshot_offset=-timedelta(minutes=6)
        )

        coverage = (await run(pglite_async_session)).coverage

        assert (
            coverage.events,
            coverage.decisions,
            coverage.with_input,
            coverage.with_exchange,
            coverage.with_retail,
            coverage.with_bet,
            coverage.bets,
            coverage.bets_with_close,
        ) == (5, 5, 2, 2, 2, 1, 1, 1)

    async def test_coverage_reports_the_share_of_inputs_quoting_each_book_of_the_set(
        self, pglite_async_session
    ) -> None:
        day = timedelta(days=1)
        await add_event(pglite_async_session, 6, KICKOFF)
        kickoff = KICKOFF + day
        await add_event(pglite_async_session, 22, kickoff, retail=None, exchange=None)
        await store_tagged(
            pglite_async_session,
            make_tagged_snapshot(
                22,
                kickoff - timedelta(minutes=65),
                [three_way_bookmaker("williamhill", RETAIL), betfair(EXCHANGE)],
                "oddsportal_live",
            ),
        )
        await add_event(pglite_async_session, 23, KICKOFF + 2 * day, retail=None, exchange=None)
        await pglite_async_session.commit()

        full = (await run(pglite_async_session)).coverage
        api = (await run(pglite_async_session, candidate(books="odds_api_uk"))).coverage

        assert full.with_input == 2
        assert (full.with_book["bet365"], full.with_book["williamhill"]) == (1, 1)
        assert full.book_share("bet365") == pytest.approx(0.5)
        assert full.with_book.keys() == BOOK_SETS[BookSet.UK_RETAIL]
        assert api.with_input == 1 and api.with_book.keys() == BOOK_SETS[BookSet.ODDS_API_UK]
        assert (api.book_share("williamhill"), api.book_share("betway")) == (1.0, 0.0)

    async def test_the_book_set_limits_the_prices_a_rule_can_take(
        self, pglite_async_session
    ) -> None:
        await add_event(pglite_async_session, 1, retail=None, exchange=None)
        await store_tagged(
            pglite_async_session,
            make_tagged_snapshot(
                1,
                T - timedelta(minutes=5),
                [
                    three_way_bookmaker("midnite", (2.6, 3.0, 3.0)),
                    three_way_bookmaker("williamhill", (2.4, 3.0, 3.0)),
                    betfair(EXCHANGE),
                ],
                "oddsportal_live",
            ),
        )
        await pglite_async_session.commit()

        full = await run(pglite_async_session)
        api = await run(pglite_async_session, candidate(books="odds_api_uk"))

        assert [b.bookmaker for b in full.bets] == ["midnite"]
        assert [b.bookmaker for b in api.bets] == ["williamhill"]

    async def test_polymarket_coverage_counts_decisions_with_a_polymarket_input(
        self, pglite_async_session
    ) -> None:
        day = timedelta(days=1)
        await add_event(pglite_async_session, 7, KICKOFF, exchange=None)
        await add_polymarket(pglite_async_session, 7)
        await add_event(pglite_async_session, 26, KICKOFF + day, exchange=None)

        coverage = (await run(pglite_async_session, polymarket_candidate())).coverage

        assert (
            coverage.decisions,
            coverage.with_input,
            coverage.with_polymarket,
            coverage.with_exchange,
            coverage.with_bet,
        ) == (2, 1, 1, 0, 1)

    async def test_totals_bets_are_settled_and_scored_on_their_line(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        session.add(
            make_epl_event(1, KICKOFF, status=EventStatus.FINAL, home_score=2, away_score=1)
        )
        retail = totals_book("bet365", {2.5: (2.3, 1.6), 3.5: (3.0, 1.6)})
        exchange = totals_book("betfair_exchange", {2.5: (2.0, 2.0), 3.5: (3.2, 1.45)})
        await store_tagged(
            session,
            make_tagged_snapshot(
                1, T - timedelta(minutes=5), [retail, exchange], "oddsportal_live"
            ),
        )
        # The close prices 2.5 only, so the bet on 3.5 has no close.
        close = totals_book("betfair_exchange", {2.5: (2.1, 1.9)})
        await store_tagged(
            session,
            make_tagged_snapshot(1, KICKOFF, [close], "football_data_uk", "kickoff"),
        )
        await session.commit()

        result = await run(session, candidate(market="totals"))

        assert result.coverage.bets == 2 and result.coverage.bets_with_close == 1
        # 3 goals: over 2.5 at 2.3 wins, under 3.5 at 1.6 wins.
        assert result.summary.pnl == pytest.approx(1.3 + 0.6)
        over_close = (1 / 2.1) / (1 / 2.1 + 1 / 1.9)
        assert result.overall is not None
        assert result.overall.mean_ev == pytest.approx(over_close * 2.3 - 1)

    async def test_an_nba_h2h_candidate_is_scored_against_its_polymarket_close(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        # After NBA's sealed 2025-26 season.
        kickoff = datetime(2026, 7, 10, 0, 0, tzinfo=UTC)
        event = make_nba_event(1, kickoff, status=EventStatus.FINAL, home_score=110, away_score=100)
        session.add(event)

        def two_way(key: str, home: float, away: float) -> dict[str, Any]:
            outcomes = [
                {"name": event.home_team, "price_decimal": home},
                {"name": event.away_team, "price_decimal": away},
            ]
            return {"key": key, "title": key, "markets": [{"key": "h2h", "outcomes": outcomes}]}

        await store_tagged(
            session,
            make_tagged_snapshot(
                1,
                kickoff - timedelta(minutes=65),
                [two_way("bet365", 2.2, 1.7), two_way("betfair_exchange", 2.0, 2.0)],
                "oddsportal_live",
            ),
        )
        polymarket = {
            "key": "polymarket",
            "markets": [{"key": "h2h", "outcomes": []}],
            "polymarket_meta": {"yes_probabilities": {"home": 0.55, "away": 0.46}},
        }
        await store_tagged(
            session,
            make_tagged_snapshot(1, kickoff - timedelta(minutes=2), [polymarket], "polymarket"),
        )
        await session.commit()

        result = await replay(
            session,
            candidate(market="h2h", leagues=["basketball_nba"]),
            date(2026, 7, 1),
            date(2026, 7, 31),
            1,
            now=NOW,
            n_boot=N_BOOT,
        )

        assert result.coverage.bets == 1 and result.coverage.bets_with_close == 1
        # The home side won at 2.2.
        assert result.summary.pnl == pytest.approx(1.2)
        assert result.overall is not None
        assert result.overall.mean_ev == pytest.approx(0.55 / 1.01 * 2.2 - 1)

    async def test_empty_range_has_no_verdict(self, pglite_async_session) -> None:
        result = await run(pglite_async_session)

        assert result.coverage.events == 0
        assert result.overall is None
        assert result.summary.verdict == "not_yet"


# The Odds API's Betfair price (0.4, 0.3, 0.3) against the home retail price of 2.2: EV -12%.
SUBSTITUTE = (2.5, 10 / 3, 10 / 3)


async def add_oddsapi(
    session: Any,
    event_id: int,
    minutes_before: float,
    prices: tuple[float, float, float] = SUBSTITUTE,
    kickoff: datetime = KICKOFF,
) -> None:
    """An Odds API historical snapshot of the event's Betfair Exchange backs."""
    event = await session.get(Event, event_id)
    book = betfair(prices, home_team=event.home_team, away_team=event.away_team)
    await store_shaped_snapshot(
        session,
        event,
        {"bookmakers": [book]},
        kickoff - timedelta(minutes=minutes_before),
        SnapshotShape(Source.ODDS_API, TimeBasis.SOURCE_STAMPED, None),
    )
    await session.commit()


async def add_fduk_close(session: Any, event_id: int, prices: tuple[float, float, float]) -> None:
    await store_tagged(
        session,
        make_tagged_snapshot(event_id, KICKOFF, [betfair(prices)], "football_data_uk", "kickoff"),
    )
    await session.commit()


class TestSubstituteClose:
    async def test_each_close_in_order_scores_the_bet_and_is_counted_by_source(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        day = timedelta(days=1)
        # Live close, which beats FDUK and the substitute.
        await add_event(session, 1, KICKOFF, close=(2.5, 3.6, 3.6))
        await add_fduk_close(session, 1, (2.0, 4.0, 4.0))
        await add_oddsapi(session, 1, 4)
        # FDUK, which beats the substitute.
        await add_event(session, 2, KICKOFF + day, close=None)
        await add_fduk_close(session, 2, (2.0, 4.0, 4.0))
        await add_oddsapi(session, 2, 4, kickoff=KICKOFF + day)
        # The substitute alone.
        await add_event(session, 3, KICKOFF + 2 * day, close=None)
        await add_oddsapi(session, 3, 4, kickoff=KICKOFF + 2 * day)
        # The Odds API price 15 minutes before kick-off is too old.
        await add_event(session, 4, KICKOFF + 3 * day, close=None)
        await add_oddsapi(session, 4, 15, kickoff=KICKOFF + 3 * day)

        result = await run(session)

        sources = {b.event_id: (b.close_source, b.p_close) for b in result.bets}
        assert sources[1][0] is Source.BETFAIR
        assert sources[2] == (Source.FOOTBALL_DATA_UK, pytest.approx(0.5))
        assert sources[3] == (Source.ODDS_API, pytest.approx(0.4))
        assert sources[4] == (None, None)
        assert result.coverage.closes == {
            Source.BETFAIR: 1,
            Source.FOOTBALL_DATA_UK: 1,
            Source.ODDS_API: 1,
        }
        assert result.league_coverage is not None
        assert result.league_coverage["soccer_epl"].closes == result.coverage.closes

    async def test_another_football_league_takes_it(self, pglite_async_session) -> None:
        session = pglite_async_session
        # Before La Liga's sealed 2025-26 season.
        kickoff = datetime(2025, 4, 10, 15, 0, tzinfo=UTC)
        await add_event(session, 1, kickoff, close=None, sport="soccer_spain_la_liga")
        await add_oddsapi(session, 1, 4, kickoff=kickoff)

        result = await replay(
            session,
            candidate(leagues=["soccer_spain_la_liga"]),
            date(2025, 4, 1),
            date(2025, 4, 30),
            1,
            now=NOW,
            n_boot=N_BOOT,
        )

        assert (result.coverage.bets, result.coverage.bets_with_close) == (1, 1)

    async def test_the_forward_test_report_does_not_take_it(self, pglite_async_session) -> None:
        session = pglite_async_session
        await add_event(session, 1, close=None)
        await add_oddsapi(session, 1, 4)
        session.add(
            Bet(
                event_id=1,
                market="1x2",
                selection="home",
                bookmaker="bet365",
                price_decimal=2.2,
                stake=1.0,
                candidate_name="gap",
                candidate_version=1,
                placed_at=T,
                settled_at=KICKOFF,
                result=BetResult.WIN,
                pnl=1.2,
            )
        )
        await session.commit()

        replayed = await run(session)
        [forward] = (await candidate_report(session, [], N_BOOT, now=NOW)).summaries

        assert replayed.summary.bets_with_close == 1
        assert replayed.overall is not None
        assert replayed.overall.mean_ev == pytest.approx(0.4 * 2.2 - 1)
        assert (forward.settled_bets, forward.bets_with_close) == (1, 0)
        assert forward.checkpoint is None


class TestHashStatus:
    async def test_reports_whether_the_recorded_hash_matches(self, pglite_async_session) -> None:
        assert (await run(pglite_async_session)).hash_status is HashStatus.MATCH
        stale = candidate(rule_sha256="0" * 64)
        assert (await run(pglite_async_session, stale)).hash_status is HashStatus.MISMATCH
        draft = candidate(rule_sha256=None)
        assert (await run(pglite_async_session, draft)).hash_status is HashStatus.ABSENT


class TestSharedScoring:
    async def test_same_bets_give_the_same_verdict_as_the_forward_report(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        bets = []
        for i in range(100):
            kickoff = KICKOFF + timedelta(hours=3 * i)  # beyond the twin window
            close = (2.0, 4.0, 4.0) if i % 2 else (2.4, 3.6, 3.6)
            await add_event(session, i + 1, kickoff, close=close)
            bets.append(
                Bet(
                    event_id=i + 1,
                    market="1x2",
                    selection="home",
                    bookmaker="bet365",
                    price_decimal=2.2,
                    stake=1.0,
                    candidate_name="gap",
                    candidate_version=1,
                    placed_at=kickoff - timedelta(minutes=60),
                    settled_at=kickoff,
                    result=BetResult.WIN,
                    pnl=1.2,
                )
            )
        session.add_all(bets)
        await session.commit()

        result = await run(session)
        [forward] = (await candidate_report(session, [], N_BOOT, now=NOW)).summaries

        assert result.summary.bets_with_close == 100
        assert result.summary.checkpoint == forward.checkpoint
        assert result.summary.verdict == forward.verdict
        assert result.summary.pnl == pytest.approx(forward.pnl)


class TestFamilySize:
    async def test_loader_reads_each_versions_own_leagues(self, pglite_async_session) -> None:
        session = pglite_async_session
        await add_event(session, 1, KICKOFF)
        for version, leagues in ((1, ["soccer_epl"]), (2, ["soccer_epl", "soccer_italy_serie_a"])):
            for minutes in (60, 120):
                session.add(
                    CandidateDecision(
                        candidate_name="gap",
                        candidate_version=version,
                        leagues=leagues,
                        event_id=1,
                        minutes_before_kickoff=minutes,
                        decision_time=KICKOFF,
                        kickoff_at_decision=KICKOFF,
                        known_at=KICKOFF,
                    )
                )
        await session.commit()

        starts = await load_decision_starts(session)

        assert starts[("gap", 1)].leagues == {"soccer_epl"}
        assert starts[("gap", 2)].leagues == {"soccer_epl", "soccer_italy_serie_a"}

    async def test_report_counts_versions_from_their_first_decision(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        await add_event(session, 1, KICKOFF)
        await add_event(session, 2, KICKOFF + timedelta(days=1))
        for version, event_id, when in (
            (1, 1, KICKOFF),
            (1, 2, KICKOFF + timedelta(days=1)),
            (2, 2, KICKOFF + timedelta(days=1)),
        ):
            session.add(
                CandidateDecision(
                    candidate_name="gap",
                    candidate_version=version,
                    leagues=["soccer_epl"],
                    event_id=event_id,
                    minutes_before_kickoff=60,
                    decision_time=when,
                    kickoff_at_decision=when,
                    known_at=when,
                )
            )
        await session.commit()

        starts = await load_decision_starts(session)
        assert starts == {
            ("gap", 1): DecisionStart(KICKOFF, frozenset({"soccer_epl"})),
            ("gap", 2): DecisionStart(KICKOFF + timedelta(days=1), frozenset({"soccer_epl"})),
        }

        # The registered gap v3 and the sibling have not decided, so only v1 and v2 count.
        registry = [candidate(version=3), candidate(name="sibling")]
        summaries = (await candidate_report(session, registry, N_BOOT, now=NOW)).summaries
        assert {(s.name, s.version): s.family_versions for s in summaries} == {
            ("gap", 3): 2,
            ("sibling", 1): 2,
        }


# The five leagues' 2025-26 season is sealed, so the pooled tests replay EPL and Serie A 2024-25.
POOLED_KICKOFF = datetime(2025, 4, 10, 15, 0, tzinfo=UTC)


class TestPooledLeagues:
    pooled = candidate(name="pooled", leagues=["soccer_epl", "soccer_italy_serie_a"])

    async def add_two_leagues(self, session: Any) -> None:
        await add_event(session, 1, POOLED_KICKOFF)
        await add_event(
            session, 2, POOLED_KICKOFF + timedelta(hours=1), sport="soccer_italy_serie_a"
        )
        await add_event(
            session,
            3,
            POOLED_KICKOFF + timedelta(days=1),
            sport="soccer_italy_serie_a",
            retail=None,
        )
        await add_event(session, 4, POOLED_KICKOFF, sport="soccer_efl_champ")

    async def replay(self, session: Any, k: int = 1) -> BacktestResult:
        return await replay(
            session, self.pooled, date(2025, 4, 1), date(2025, 4, 30), k, now=NOW, n_boot=N_BOOT
        )

    async def test_overlapping_day_ranges_are_refused(self, pglite_async_session) -> None:
        ranges = {
            "soccer_epl": [
                (date(2025, 4, 1), date(2025, 4, 10)),
                (date(2025, 4, 10), date(2025, 4, 30)),
            ]
        }
        with pytest.raises(ValueError, match="soccer_epl: day ranges overlap on 2025-04-10"):
            await collect(pglite_async_session, self.pooled, ranges)

    async def test_a_pooled_draft_backtests_its_leagues_as_one_series(
        self, pglite_async_session
    ) -> None:
        await self.add_two_leagues(pglite_async_session)

        result = await self.replay(pglite_async_session)

        assert result.coverage.events == 3 and result.coverage.bets == 2
        assert [b.sport_key for b in result.summary.leagues] == [
            "soccer_epl",
            "soccer_italy_serie_a",
        ]
        assert all(b.bets_with_close == 1 for b in result.summary.leagues)
        assert result.overall is not None and result.overall.n == 2
        assert result.league_coverage is not None
        epl, serie_a = (result.league_coverage[s] for s in self.pooled.leagues)
        assert (epl.events, epl.decisions, epl.bets) == (1, 1, 1)
        assert (serie_a.events, serie_a.with_input, serie_a.bets) == (2, 1, 1)

    async def test_its_k_counts_the_single_league_versions_it_intersects(
        self, pglite_async_session
    ) -> None:
        session = pglite_async_session
        await self.add_two_leagues(session)
        decided = POOLED_KICKOFF - timedelta(minutes=60)
        for name in ("epl-only", "champ-only"):
            session.add(
                CandidateDecision(
                    candidate_name=name,
                    candidate_version=1,
                    leagues=["soccer_epl" if name == "epl-only" else "soccer_efl_champ"],
                    event_id=1,
                    minutes_before_kickoff=60,
                    decision_time=decided,
                    kickoff_at_decision=POOLED_KICKOFF,
                    known_at=decided,
                )
            )
        await session.commit()
        registry = [
            candidate(name="epl-only"),
            candidate(name="champ-only", leagues=["soccer_efl_champ"]),
        ]

        starts = family_starts(
            self.pooled, registry, await load_decision_starts(session), ("pooled", 1), NOW
        )
        k = family_size_at(starts, NOW)

        assert k == 2
        assert (await self.replay(session, k)).summary.family_versions == 2


def model_candidate(**params: Any) -> RuleCandidate:
    return candidate(
        name="model",
        rule="retail_ev_model",
        rule_sha256="0" * 64,
        params={
            "model": "retail_ev_price_only",
            "threshold": 0.01,
            "training_matches": 3,
            "refit_every_matches": 1,
            "tuning_trials": 2,
            "tuning_seed": 0,
            "tuning_min_train_matches": 1,
            "tuning_step_matches": 1,
            "minutes_before_kickoff": [60],
            "max_input_age_minutes": 10,
            **params,
        },
    )


# A week apart, so each tuning fold has a training match a full decision window before it.
WEEK = timedelta(days=8)


async def add_weeks(session: Any, n: int) -> list[int]:
    ids = [10 + i for i in range(n)]
    for i, event_id in enumerate(ids):
        await add_event(session, event_id, KICKOFF + i * WEEK, away_team=f"Team {i}")
    return ids


async def run_model(session: Any, cand: RuleCandidate, **kwargs: Any):
    return await replay(
        session, cand, date(2026, 4, 1), date(2026, 6, 30), 1, now=NOW, n_boot=N_BOOT, **kwargs
    )


class TestModelReplay:
    async def test_scores_only_the_matches_after_the_training_prefix(
        self, pglite_async_session
    ) -> None:
        ids = await add_weeks(pglite_async_session, 5)

        result = await run_model(pglite_async_session, model_candidate())

        assert result.range_events == 5
        assert result.tuning is not None and result.tuning.folds == 2
        assert result.decided_event_ids == tuple(ids[3:])
        assert result.coverage.events == 2 and result.coverage.decisions == 2
        assert [(r.training_matches, r.event_ids) for r in result.refits] == [
            (3, (ids[3],)),
            (4, (ids[4],)),
        ]

    async def test_a_model_that_learns_nothing_bets_like_the_exchange_gap(
        self, pglite_async_session
    ) -> None:
        # The close equals the exchange price at t, so the residual is zero and the
        # prediction is the baseline: the same EV the exchange-gap rule computes.
        ids = await add_weeks(pglite_async_session, 5)

        model = await run_model(pglite_async_session, model_candidate())
        gap = await run_model(
            pglite_async_session, candidate(), only_events=model.decided_event_ids
        )

        assert model.coverage.bets == gap.coverage.bets == 2
        assert gap.coverage.events == 2 and gap.range_events == 5
        assert model.overall is not None and gap.overall is not None
        assert model.overall.mean_ev == pytest.approx(gap.overall.mean_ev)
        assert gap.decided_event_ids is None and set(ids[3:]) == set(model.decided_event_ids)

    async def test_trains_only_on_matches_kicked_off_before_the_refit(
        self, pglite_async_session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # m2 kicks off 30 minutes before m3 and after m3's KO-60 decision.
        await add_event(pglite_async_session, 10, KICKOFF, away_team="A")
        await add_event(pglite_async_session, 11, KICKOFF + WEEK, away_team="B")
        await add_event(
            pglite_async_session, 12, KICKOFF + 2 * WEEK - timedelta(minutes=30), away_team="C"
        )
        await add_event(pglite_async_session, 13, KICKOFF + 2 * WEEK, away_team="D")
        from odds_analytics import candidate_model

        real = candidate_model.fit_model
        seen: list[set[str]] = []

        def fit(market: str, rows: Any, params: Any) -> Any:
            seen.append({r.event_id for r in rows})
            return real(market, rows, params)

        monkeypatch.setattr(candidate_model, "fit_model", fit)

        result = await run_model(pglite_async_session, model_candidate())

        assert seen == [{10, 11}]
        assert result.refits[0].training_matches == 2

    async def test_scored_matches_never_reach_tuning(
        self, pglite_async_session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ids = await add_weeks(pglite_async_session, 5)
        from odds_analytics import candidate_model

        real = candidate_model.choose_hyperparameters
        seen: set[str] = set()

        def tune(market: str, folds: Any, params: Any) -> Any:
            seen.update(r.event_id for train, val in folds for r in [*train, *val])
            return real(market, folds, params)

        monkeypatch.setattr(candidate_model, "choose_hyperparameters", tune)

        await run_model(pglite_async_session, model_candidate())

        assert seen == set(ids[:3])

    async def _tuned_on(
        self, session: Any, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[set[str], Any]:
        from odds_analytics import candidate_model

        real = candidate_model.choose_hyperparameters
        seen: set[str] = set()

        def tune(market: str, folds: Any, params: Any) -> Any:
            seen.update(r.event_id for train, val in folds for r in [*train, *val])
            return real(market, folds, params)

        monkeypatch.setattr(candidate_model, "choose_hyperparameters", tune)
        return seen, await run_model(session, model_candidate())

    async def test_a_match_tied_with_the_last_training_match_is_training_only(
        self, pglite_async_session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for i, kickoff in enumerate([KICKOFF, KICKOFF + WEEK, *[KICKOFF + 2 * WEEK] * 2]):
            await add_event(pglite_async_session, 10 + i, kickoff, away_team=f"T{i}")
        await add_event(pglite_async_session, 14, KICKOFF + 3 * WEEK, away_team="T4")

        seen, result = await self._tuned_on(pglite_async_session, monkeypatch)

        assert result.decided_event_ids == (14,)
        assert seen == {10, 11, 12, 13}

    async def test_tuning_ends_before_the_first_scored_decision(
        self, pglite_async_session, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # m2 kicks off after m3's KO-60 decision, so its close is not known then.
        await add_event(pglite_async_session, 10, KICKOFF, away_team="T0")
        await add_event(pglite_async_session, 11, KICKOFF + WEEK, away_team="T1")
        await add_event(pglite_async_session, 12, KICKOFF + 2 * WEEK, away_team="T2")
        await add_event(
            pglite_async_session, 13, KICKOFF + 2 * WEEK + timedelta(minutes=30), away_team="T3"
        )

        seen, result = await self._tuned_on(pglite_async_session, monkeypatch)

        assert result.decided_event_ids == (13,)
        assert seen == {10, 11}
        assert result.tuning is not None and result.tuning.tuning_matches == 2
        assert set(result.library_versions or {}) == {"xgboost", "optuna", "numpy"}

    async def test_labels_come_only_from_a_live_close(self, pglite_async_session) -> None:
        # Closed only by FDUK, published after the refit, no training match has a label.
        for i in range(5):
            kickoff = KICKOFF + i * WEEK
            await add_event(pglite_async_session, 10 + i, kickoff, away_team=f"T{i}", close=None)
            await store_tagged(
                pglite_async_session,
                make_tagged_snapshot(
                    10 + i,
                    kickoff,
                    [betfair(EXCHANGE, home_team="Arsenal", away_team=f"T{i}")],
                    "football_data_uk",
                    "kickoff",
                ),
            )
        await pglite_async_session.commit()

        with pytest.raises(ValueError, match="no tuning fold"):
            await run_model(pglite_async_session, model_candidate())

    async def test_cannot_be_restricted_to_other_events(self, pglite_async_session) -> None:
        with pytest.raises(ValueError, match="model rule"):
            await run(pglite_async_session, model_candidate(), only_events={999})
