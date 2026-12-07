"""The backfill audit's coverage, call reconciliation and near-kick-off arithmetic."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from odds_analytics.backfill_plan import Band, Call, Game, Manifest, Target
from odds_core.quotes import Quote
from odds_core.vocabulary import Market, PriceOutcome, Side, Source, TimeBasis

from scripts import audit_backfill as audit

MANIFEST = Manifest.load(
    Path(__file__).parents[2] / "backfills" / "odds-api-bundesliga-2024-26.yaml"
)
KICKOFF = datetime(2025, 3, 1, 14, 30, tzinfo=UTC)
# A grid time of the manifest's 5-minute grid, 38 s past the mark.
GRID = datetime(2025, 3, 1, 14, 25, 38, tzinfo=UTC)
NEAR = Band(min_lead_minutes=1, max_lead_minutes=120, max_input_age_minutes=10)


def every(start: datetime, end: datetime, step: timedelta) -> list[datetime]:
    out = []
    t = start
    while t <= end:
        out.append(t)
        t += step
    return out


class TestBandCoverage:
    def test_snapshots_every_max_age_serve_every_decision(self) -> None:
        snaps = every(KICKOFF - timedelta(minutes=130, seconds=22), KICKOFF, timedelta(minutes=10))
        cov = audit.band_coverage(KICKOFF, snaps, NEAR)
        assert (cov.served, cov.total) == (120, 120)

    def test_decisions_before_the_first_snapshot_are_not_listed(self) -> None:
        # Listed 60 min before kick-off, then every 5 min: decisions KO-120..KO-61 are unlisted.
        snaps = every(KICKOFF - timedelta(minutes=60), KICKOFF, timedelta(minutes=5))
        cov = audit.band_coverage(KICKOFF, snaps, NEAR)
        assert cov.served == 60
        assert cov.before_listing == 60
        assert cov.in_gaps == 0

    def test_a_missing_snapshot_leaves_decisions_unserved_after_its_max_age(self) -> None:
        start = KICKOFF - timedelta(minutes=125)
        snaps = [
            t
            for t in every(start, KICKOFF, timedelta(minutes=5))
            if t != KICKOFF - timedelta(minutes=60)
        ]
        cov = audit.band_coverage(KICKOFF, snaps, NEAR)
        # With a 5-minute grid and a 10-minute max age, one missing snapshot loses nothing.
        assert cov.served == 120

    def test_unserved_decisions_a_gap_would_have_served_count_as_gap(self) -> None:
        start = KICKOFF - timedelta(minutes=130)
        hole = (KICKOFF - timedelta(minutes=70), KICKOFF - timedelta(minutes=40))
        snaps = [
            t for t in every(start, KICKOFF, timedelta(minutes=10)) if not hole[0] < t < hole[1]
        ]
        gap = audit.Gap(planned=KICKOFF - timedelta(minutes=60), returned=hole[0], next=hole[1])
        cov = audit.band_coverage(KICKOFF, snaps, NEAR, [gap])
        # The 70-minute snapshot serves to KO-60; KO-59..KO-41 are unserved, KO-59..KO-50 within
        # the planned snapshot's max age.
        assert cov.total - cov.served == 19
        assert cov.in_gaps == 10
        assert cov.before_listing == 0

    def test_a_snapshot_exactly_max_age_old_serves(self) -> None:
        # Every 11 minutes, the oldest input a decision reads is exactly the 10-minute max age.
        snaps = every(KICKOFF - timedelta(minutes=131), KICKOFF, timedelta(minutes=11))
        assert audit.band_coverage(KICKOFF, snaps, NEAR).served == 120
        sparser = every(KICKOFF - timedelta(minutes=132), KICKOFF, timedelta(minutes=12))
        assert audit.band_coverage(KICKOFF, sparser, NEAR).served < 120

    def test_decisions_before_listing_are_not_counted_as_gap(self) -> None:
        snaps = [KICKOFF - timedelta(minutes=30)]
        gap = audit.Gap(
            planned=KICKOFF - timedelta(minutes=100),
            returned=KICKOFF - timedelta(hours=5),
            next=None,
        )
        cov = audit.band_coverage(KICKOFF, snaps, NEAR, [gap])
        assert cov.before_listing == 90
        assert cov.in_gaps == 0

    def test_no_snapshots_leaves_every_decision_unlisted(self) -> None:
        cov = audit.band_coverage(KICKOFF, [], NEAR)
        assert (cov.served, cov.before_listing) == (0, 120)


class TestOffPhase:
    @pytest.mark.parametrize(
        ("offset", "expected"),
        [
            (timedelta(0), False),
            (timedelta(seconds=-38), False),
            (timedelta(seconds=22), False),
            # Stamped across the minute boundary, as 04:26:09 for 04:25:38.
            (timedelta(seconds=31), True),
            (timedelta(seconds=-46), True),
            (timedelta(minutes=2, seconds=19), True),
        ],
    )
    def test_off_phase_is_outside_the_nearest_grid_time_minute(
        self, offset: timedelta, expected: bool
    ) -> None:
        assert audit.off_phase(MANIFEST, GRID + offset) is expected

    def test_a_snapshot_before_the_grid_is_off_phase(self) -> None:
        assert audit.off_phase(MANIFEST, MANIFEST.snapshot_grid[0].start - timedelta(hours=1))


def call(time: datetime, *event_ids: int) -> Call:
    return Call(time, tuple(Target(Game(e, KICKOFF), NEAR, time, time) for e in event_ids))


class TestReconcileCalls:
    def test_a_served_game_stored_in_the_call_window_stores_the_call(self) -> None:
        rec = audit.reconcile_calls(
            MANIFEST, [call(GRID, 1)], {1: [GRID + timedelta(seconds=2)]}, []
        )
        assert (rec.stored, rec.gap, rec.missing, rec.unplanned) == (1, 0, (), ())

    def test_a_snapshot_of_a_game_the_call_does_not_serve_does_not_store_it(self) -> None:
        # The executor's skip looks only at the games the call serves.
        rec = audit.reconcile_calls(MANIFEST, [call(GRID, 1)], {2: [GRID]}, [])
        assert rec.stored == 0
        assert rec.missing == (GRID,)
        assert rec.unplanned == (GRID,)

    def test_an_off_phase_snapshot_still_stores_its_call(self) -> None:
        rec = audit.reconcile_calls(
            MANIFEST, [call(GRID, 1)], {1: [GRID + timedelta(seconds=31)]}, []
        )
        assert rec.stored == 1

    def test_the_window_opens_at_the_previous_grid_times_request(self) -> None:
        # Stamped just after the previous grid time's request time: this call's response.
        previous_request = MANIFEST.request_time(GRID - timedelta(minutes=5))
        rec = audit.reconcile_calls(
            MANIFEST, [call(GRID, 1)], {1: [previous_request + timedelta(seconds=1)]}, []
        )
        assert rec.stored == 1
        rec = audit.reconcile_calls(MANIFEST, [call(GRID, 1)], {1: [previous_request]}, [])
        assert rec.missing == (GRID,)

    def test_a_call_serving_no_game_counts_as_stored(self) -> None:
        assert audit.reconcile_calls(MANIFEST, [call(GRID)], {}, []).stored == 1

    def test_a_gap_covers_its_call_and_calls_inside_its_hole(self) -> None:
        returned = GRID - timedelta(hours=3)
        gap = audit.Gap(planned=GRID, returned=returned, next=GRID + timedelta(minutes=12))
        later = GRID + timedelta(minutes=5)
        rec = audit.reconcile_calls(
            MANIFEST, [call(GRID, 1), call(later, 1)], {1: [returned]}, [gap]
        )
        assert (rec.stored, rec.gap, rec.missing) == (0, 2, ())
        assert rec.unplanned == (returned,)

    def test_a_gap_without_a_next_snapshot_covers_only_its_own_call(self) -> None:
        returned = GRID - timedelta(hours=3)
        gap = audit.Gap(planned=GRID, returned=returned, next=None)
        later = GRID + timedelta(minutes=5)
        rec = audit.reconcile_calls(
            MANIFEST, [call(GRID, 1), call(later, 1)], {1: [returned]}, [gap]
        )
        assert rec.gap == 1
        assert rec.missing == (later,)


class TestGapWithNoReturnedSnapshot:
    def test_it_covers_the_calls_before_its_next_snapshot_and_prints_as_no_snapshot(self) -> None:
        gap = audit.Gap(planned=GRID, returned=None, next=GRID + timedelta(minutes=12))
        later = GRID + timedelta(minutes=5)
        rec = audit.reconcile_calls(MANIFEST, [call(GRID, 1), call(later, 1)], {}, [gap])

        assert (rec.stored, rec.gap, rec.missing) == (0, 2, ())
        assert audit.gap_row(gap) == ("2025-03-01T14:25:38Z", "no snapshot", "2025-03-01T14:37:38Z")


class TestCallsBeforeListing:
    def test_a_call_serving_only_unlisted_games_is_reported(self) -> None:
        listed = {1: GRID + timedelta(hours=1), 2: GRID + timedelta(hours=2)}
        assert audit.calls_before_listing([call(GRID, 1, 2)], listed) == [GRID]

    def test_one_listed_game_is_enough(self) -> None:
        listed = {1: GRID + timedelta(seconds=3), 2: GRID + timedelta(hours=2)}
        assert audit.calls_before_listing([call(GRID, 1, 2)], listed) == []

    def test_a_game_never_stored_counts_as_unlisted(self) -> None:
        assert audit.calls_before_listing([call(GRID, 1)], {}) == [GRID]


def exchange_quotes(
    snapshot_id: int, time: datetime, prices: dict[PriceOutcome, float]
) -> list[Quote]:
    return [
        Quote(
            snapshot_id=snapshot_id,
            event_id=1,
            snapshot_time=time,
            created_at=time,
            source=Source.ODDS_API,
            market=Market.ONE_X_TWO,
            time_basis=TimeBasis.SOURCE_STAMPED,
            in_play=None,
            market_status=None,
            total_matched=None,
            market_start_time=None,
            bookmaker="betfair_exchange",
            outcome=outcome,
            line=None,
            side=Side.BACK,
            price=price,
            size=None,
            matched=None,
            changed_at=None,
        )
        for outcome, price in prices.items()
    ]


TIGHT = {PriceOutcome.HOME: 2.0, PriceOutcome.DRAW: 3.6, PriceOutcome.AWAY: 4.2}
WIDE = {PriceOutcome.HOME: 1.8, PriceOutcome.DRAW: 3.0, PriceOutcome.AWAY: 3.5}
NO_DRAW = {PriceOutcome.HOME: 2.0, PriceOutcome.AWAY: 4.2}


class TestClosePoint:
    def test_latest_usable_price_at_or_before_kickoff(self) -> None:
        quoted = exchange_quotes(1, KICKOFF - timedelta(minutes=9), TIGHT) + exchange_quotes(
            2, KICKOFF - timedelta(minutes=4), TIGHT
        )
        point = audit.close_point(KICKOFF, quoted, Market.ONE_X_TWO)
        assert point.age == point.usable_age == timedelta(minutes=4)
        assert point.complete

    def test_snapshots_after_kickoff_are_ignored(self) -> None:
        quoted = exchange_quotes(1, KICKOFF - timedelta(minutes=9), TIGHT) + exchange_quotes(
            2, KICKOFF + timedelta(minutes=1), TIGHT
        )
        assert audit.close_point(KICKOFF, quoted, Market.ONE_X_TWO).age == timedelta(minutes=9)

    def test_a_wide_book_is_not_usable(self) -> None:
        quoted = exchange_quotes(1, KICKOFF - timedelta(minutes=9), TIGHT) + exchange_quotes(
            2, KICKOFF - timedelta(minutes=4), WIDE
        )
        point = audit.close_point(KICKOFF, quoted, Market.ONE_X_TWO)
        assert point.age == timedelta(minutes=4)
        assert point.usable_age == timedelta(minutes=9)

    def test_a_missing_outcome_is_incomplete(self) -> None:
        quoted = exchange_quotes(1, KICKOFF - timedelta(minutes=4), NO_DRAW)
        point = audit.close_point(KICKOFF, quoted, Market.ONE_X_TWO)
        assert not point.complete
        assert point.usable_age is None

    def test_no_quotes(self) -> None:
        point = audit.close_point(KICKOFF, [], Market.ONE_X_TWO)
        assert (point.age, point.complete, point.usable_age) == (None, False, None)


class TestSummaries:
    def test_share_within_counts_missing_ages_in_the_denominator(self) -> None:
        ages = [timedelta(minutes=4), timedelta(minutes=7), None, timedelta(minutes=12)]
        assert audit.share_within(ages, 5) == 0.25
        assert audit.share_within(ages, 10) == 0.5

    def test_book_role_and_aliases(self) -> None:
        assert audit.book_role("ladbrokes") == "UK retail"
        assert audit.book_role("betfair_exchange") == "exchange"
        assert audit.book_role("casumo") == "neither"
        assert "betfair_ex_uk" in audit.book_aliases("betfair_exchange")
        assert audit.book_aliases("casumo") == []


class TestSeal:
    def test_a_kickoff_in_a_sealed_window_seals_the_season(self) -> None:
        assert audit.is_sealed("soccer_spain_la_liga", [datetime(2025, 10, 4, 19, tzinfo=UTC)])
        assert audit.is_sealed("soccer_efl_champ", [datetime(2026, 5, 2, 11, 30, tzinfo=UTC)])

    def test_development_days_are_not_sealed(self) -> None:
        assert not audit.is_sealed("soccer_spain_la_liga", [datetime(2025, 3, 1, 19, tzinfo=UTC)])
        assert not audit.is_sealed("soccer_epl", [datetime(2024, 8, 17, 14, tzinfo=UTC)])
        assert not audit.is_sealed("soccer_epl", [datetime(2023, 4, 8, 14, tzinfo=UTC)])

    def test_a_sealed_section_omits_the_price_derived_rows(self) -> None:
        points = [
            audit.ClosePoint(
                age=timedelta(minutes=4), usable_age=timedelta(minutes=4), complete=True
            )
        ]
        sealed = "\n".join(audit.near_close_lines("2025-26", 1, points, sealed=True))
        open_ = "\n".join(audit.near_close_lines("2024-25", 1, points, sealed=False))
        assert "Any exchange quote" in sealed
        assert "Usable" not in sealed and "overround" not in sealed and "back price" not in sealed
        assert "Usable" in open_ and "overround" in open_ and "back price" in open_
