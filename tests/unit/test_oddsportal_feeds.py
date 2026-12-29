"""The process's match feed queue and the windows candidates need feeds in."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from odds_core.vocabulary import Market
from odds_lambda import oddsportal_feeds
from odds_lambda.oddsportal_feeds import (
    OUTAGE_AGE,
    OUTAGE_FAILURES,
    FeedPaceSettings,
    FeedQueue,
    FeedTier,
    InputPoint,
    Rank,
    Window,
    WindowClosed,
    next_decision_window,
)

from tests.virtual_time import VirtualTime

START = datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
INTERVAL = timedelta(seconds=105)
HOUR = Window(START, START + timedelta(hours=1))


def after(seconds: float) -> datetime:
    return START + timedelta(seconds=seconds)


@pytest.fixture
def time(monkeypatch: pytest.MonkeyPatch) -> VirtualTime:
    virtual = VirtualTime(START)
    monkeypatch.setattr(oddsportal_feeds, "_sleep", virtual.sleep)
    return virtual


@pytest.fixture
def queue(time: VirtualTime) -> FeedQueue:
    return FeedQueue(INTERVAL, clock=time.now)


async def serve(
    queue: FeedQueue, requests: Sequence[tuple[str, Rank, Window]]
) -> list[tuple[str, float | None]]:
    """Each request's name and the second it was granted at, in the order they ended."""
    ended: list[tuple[str, float | None]] = []

    async def ask(name: str, rank: Rank, window: Window) -> None:
        try:
            await queue.slot(rank, window)
        except WindowClosed:
            ended.append((name, None))
        else:
            ended.append((name, (queue.now() - START).total_seconds()))

    await asyncio.gather(*(ask(*request) for request in requests))
    return ended


class TestFeedQueue:
    async def test_grants_one_request_every_interval_by_rank(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        requests = [
            ("routine", (FeedTier.ROUTINE, 0), HOUR),
            ("nba", (FeedTier.NBA, 0), HOUR),
            ("late decision", (FeedTier.DECISION, 2), HOUR),
            ("early decision", (FeedTier.DECISION, 1), HOUR),
        ]

        # The first request to arrive finds the slot free.
        assert await time.run(serve(queue, requests)) == [
            ("early decision", 0),
            ("late decision", 105),
            ("nba", 210),
            ("routine", 315),
        ]

    async def test_a_request_that_arrives_during_the_wait_can_go_first(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        async def scenario() -> list[tuple[str, float | None]]:
            async def late() -> list[tuple[str, float | None]]:
                await time.sleep(50)
                return await serve(queue, [("decision", (FeedTier.DECISION,), HOUR)])

            routine = [(f"routine {i}", (FeedTier.ROUTINE, i), HOUR) for i in range(3)]
            first, second = await asyncio.gather(serve(queue, routine), late())
            return sorted(first + second, key=lambda ended: ended[1] or 0)

        assert await time.run(scenario()) == [
            ("routine 0", 0),
            ("decision", 105),
            ("routine 1", 210),
            ("routine 2", 315),
        ]

    async def test_a_window_is_neither_served_early_nor_late(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        requests = [
            ("opens later", (FeedTier.DECISION, 1), Window(after(150), after(600))),
            ("routine", (FeedTier.ROUTINE, 1), HOUR),
            ("closes first", (FeedTier.ROUTINE, 2), Window(START, after(60))),
        ]

        assert await time.run(serve(queue, requests)) == [
            ("routine", 0),
            ("closes first", None),
            ("opens later", 150),
        ]

    async def test_an_early_request_follows_its_tier_but_goes_before_the_next(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        early = Window(START, after(900), best_from=after(600))
        requests = [
            ("nba", (FeedTier.NBA, 0), HOUR),
            ("early", (FeedTier.DECISION, 1), early),
            ("due", (FeedTier.DECISION, 2), HOUR),
        ]

        assert [name for name, _ in await time.run(serve(queue, requests))] == [
            "due",
            "early",
            "nba",
        ]

    async def test_a_cancelled_request_gives_up_its_place(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        async def scenario() -> list[tuple[str, float | None]]:
            await queue.slot((FeedTier.ROUTINE,), HOUR)
            given_up = asyncio.create_task(queue.slot((FeedTier.DECISION,), HOUR))
            kept = asyncio.create_task(serve(queue, [("kept", (FeedTier.ROUTINE,), HOUR)]))
            await time.sleep(10)
            given_up.cancel()
            return await kept

        assert await time.run(scenario()) == [("kept", 105)]

    async def test_an_outage_needs_both_time_and_failures_and_ends_with_one_feed(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        for _ in range(OUTAGE_FAILURES):
            queue.record_response(served=False)
        assert queue.outage() is None

        time.moment += OUTAGE_AGE
        assert f"{OUTAGE_FAILURES} match feed requests failed" in (queue.outage() or "")

        queue.record_response(served=True)
        assert queue.outage() is None

        queue.record_response(served=False)
        time.moment += OUTAGE_AGE
        assert queue.outage() is None

    def test_the_interval_is_a_setting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ODDSPORTAL_FEED_INTERVAL_SECONDS", "30")

        assert FeedPaceSettings(_env_file=None).feed_interval_seconds == 30


KICKOFF = START + timedelta(hours=8)


def point(before: int, max_age: int = 10) -> InputPoint:
    return InputPoint(Market.ONE_X_TWO, timedelta(minutes=before), timedelta(minutes=max_age))


def to_kickoff(minutes: int) -> datetime:
    return KICKOFF - timedelta(minutes=minutes)


class TestNextDecisionWindow:
    @pytest.mark.parametrize(
        ("points", "expected"),
        [
            # A lone point: the snapshot may be as old as the rule allows.
            ([point(60)], (70, 60, 70)),
            # Points 5 minutes apart share half their windows: one fetch there serves both.
            ([point(60), point(55)], (70, 60, 65)),
            # Points 10 minutes apart share only an instant.
            ([point(60), point(50)], (70, 60, 70)),
            # A long lookback window is best served where a decision also accepts the fetch.
            ([point(240, 60), point(235)], (300, 240, 245)),
        ],
    )
    def test_the_window_is_the_first_points_and_best_where_others_share_it(
        self, points: list[InputPoint], expected: tuple[int, int, int]
    ) -> None:
        opens, closes, best_from = map(to_kickoff, expected)

        assert next_decision_window(points, KICKOFF, START, None, INTERVAL) == Window(
            opens, closes, best_from
        )

    def test_a_served_point_needs_no_second_fetch(self) -> None:
        points = [point(60), point(55), point(30)]

        window = next_decision_window(points, KICKOFF, to_kickoff(62), to_kickoff(63), INTERVAL)

        assert window == Window(to_kickoff(40), to_kickoff(30), to_kickoff(40))

    def test_a_point_missed_leaves_the_others_that_shared_its_window(self) -> None:
        points = [point(60), point(55)]

        window = next_decision_window(points, KICKOFF, to_kickoff(59), None, INTERVAL)

        assert window == Window(to_kickoff(65), to_kickoff(55), to_kickoff(65))

    def test_no_window_is_left_after_the_last_point(self) -> None:
        assert next_decision_window([point(60)], KICKOFF, to_kickoff(60), None, INTERVAL) is None
