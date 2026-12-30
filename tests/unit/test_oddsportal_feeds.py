"""The process's match feed queue and the windows candidates need feeds in."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from odds_core.vocabulary import Market
from odds_lambda import oddsportal_feeds
from odds_lambda.oddsportal_client import OddsPortalError, OddsPortalUnavailable, SiteHold
from odds_lambda.oddsportal_feeds import (
    COPY_RETRY,
    OUTAGE_AGE,
    OUTAGE_FAILURES,
    FeedPaceSettings,
    FeedQueue,
    FeedTier,
    InputPoint,
    Rank,
    SiteCopies,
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

    async def test_a_throttled_queue_waits_longer_until_a_feed_is_served(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        granted: list[float] = []

        async def scenario() -> None:
            for answer in ("429", "429", "notFound", "served", "served"):
                await queue.slot((FeedTier.ROUTINE,), Window(START, after(9000)))
                granted.append((time.now() - START).total_seconds())
                queue.record_response(served=answer == "served", throttled=answer == "429")

        await time.run(scenario())

        gaps = [later - earlier for earlier, later in itertools.pairwise(granted)]
        assert gaps == [210, 420, 420, 105]

    async def test_refused_pages_thin_the_feeds_out_but_never_stop_them(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        async def pages() -> None:
            for _ in range(60):
                queue.slow_down()
                await time.sleep(60)

        async def scenario() -> list[tuple[str, float | None]]:
            feeds = [(f"feed {i}", (FeedTier.ROUTINE, i), HOUR) for i in range(20)]
            ended, _ = await asyncio.gather(serve(queue, feeds), pages())
            return ended

        granted = [at for _, at in await time.run(scenario()) if at is not None]
        assert len(granted) >= 8

    async def test_an_answer_to_an_older_request_does_not_end_a_slowdown(
        self, time: VirtualTime, queue: FeedQueue
    ) -> None:
        async def scenario() -> float:
            await queue.slot((FeedTier.ROUTINE,), HOUR)
            await time.sleep(5)
            queue.slow_down()
            queue.record_response(served=True)
            await queue.slot((FeedTier.ROUTINE,), HOUR)
            return (time.now() - START).total_seconds()

        assert await time.run(scenario()) == 210

    async def test_no_slot_is_granted_while_the_site_asks_for_no_requests(
        self, time: VirtualTime
    ) -> None:
        hold = SiteHold(time.now)
        queue = FeedQueue(INTERVAL, clock=time.now, hold=hold)

        async def scenario() -> float:
            await queue.slot((FeedTier.DECISION,), HOUR)
            hold.ask(timedelta(minutes=20))
            # Not even a feed served meanwhile shortens it.
            queue.record_response(served=True)
            await queue.slot((FeedTier.DECISION,), HOUR)
            return (time.now() - START).total_seconds()

        assert await time.run(scenario()) == 1200

    async def test_a_long_wait_the_site_asks_for_is_an_outage_to_its_end(
        self, time: VirtualTime
    ) -> None:
        hold = SiteHold(time.now)
        queue = FeedQueue(INTERVAL, clock=time.now, hold=hold)
        hold.ask(OUTAGE_AGE)
        time.moment += OUTAGE_AGE / 2

        assert "asks for no requests" in (queue.outage() or "")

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


class TestSiteCopies:
    FRESH, USABLE = timedelta(minutes=30), timedelta(hours=6)

    async def _get(self, copies: SiteCopies, fetch: AsyncMock) -> object:
        return await copies.get("page", fetch, fresh=self.FRESH, usable=self.USABLE)

    async def test_a_fresh_copy_is_not_fetched_again(self) -> None:
        time = VirtualTime(START)
        copies = SiteCopies(time.now)
        fetch = AsyncMock(side_effect=["first", "second"])

        assert await self._get(copies, fetch) == "first"
        time.moment += self.FRESH / 2
        assert await self._get(copies, fetch) == "first"
        time.moment += self.FRESH
        assert await self._get(copies, fetch) == "second"

    async def test_runs_that_start_together_share_one_request(self) -> None:
        copies = SiteCopies(VirtualTime(START).now)
        fetch = AsyncMock(return_value="page")

        await asyncio.gather(*(self._get(copies, fetch) for _ in range(3)))

        fetch.assert_awaited_once()

    async def test_a_refused_page_is_left_alone_for_a_while(self) -> None:
        time = VirtualTime(START)
        copies = SiteCopies(time.now)
        fetch = AsyncMock(side_effect=["first", OddsPortalUnavailable("refused"), "second"])
        await self._get(copies, fetch)
        time.moment += self.FRESH

        assert [await self._get(copies, fetch) for _ in range(2)] == ["first", "first"]
        time.moment += COPY_RETRY
        assert await self._get(copies, fetch) == "second"

    async def test_an_older_copy_serves_when_the_site_refuses_until_it_is_too_old(self) -> None:
        time = VirtualTime(START)
        copies = SiteCopies(time.now)
        fetch = AsyncMock(
            side_effect=[
                "first",
                OddsPortalUnavailable("refused"),
                OddsPortalUnavailable("refused"),
            ]
        )
        await self._get(copies, fetch)

        time.moment += self.USABLE / 2
        assert await self._get(copies, fetch) == "first"
        time.moment += self.USABLE
        with pytest.raises(OddsPortalUnavailable, match="refused"):
            await self._get(copies, fetch)

    async def test_a_page_that_cannot_be_read_is_never_hidden_by_an_older_copy(self) -> None:
        time = VirtualTime(START)
        copies = SiteCopies(time.now)
        fetch = AsyncMock(side_effect=["first", OddsPortalError("format changed")])
        await self._get(copies, fetch)
        time.moment += self.FRESH

        with pytest.raises(OddsPortalError, match="format changed"):
            await self._get(copies, fetch)
