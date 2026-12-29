"""A clock that jumps to the next sleeper's wake-up whenever every task is waiting."""

from __future__ import annotations

import asyncio
import heapq
import itertools
from collections.abc import Coroutine
from datetime import datetime, timedelta
from typing import Any

_SETTLE_PASSES = 60


class VirtualTime:
    """``io_seconds`` is real time given to database or socket work before each jump."""

    def __init__(self, start: datetime, io_seconds: float = 0) -> None:
        self._io_seconds = io_seconds
        self.moment = start
        self._order = itertools.count()
        self._sleepers: list[tuple[datetime, int, asyncio.Future[None]]] = []

    def now(self) -> datetime:
        return self.moment

    async def sleep(self, seconds: float) -> None:
        woken = asyncio.get_running_loop().create_future()
        wake = self.moment + timedelta(seconds=seconds)
        heapq.heappush(self._sleepers, (wake, next(self._order), woken))
        await woken

    async def run[T](self, work: Coroutine[Any, Any, T], until: datetime | None = None) -> T:
        """Run ``work`` to its end, or cancel it at ``until``."""
        task = asyncio.ensure_future(work)
        while True:
            for _ in range(_SETTLE_PASSES):
                await asyncio.sleep(0)
            if self._io_seconds and not task.done():
                await asyncio.sleep(self._io_seconds)
            if task.done():
                return task.result()
            while self._sleepers and self._sleepers[0][2].done():
                heapq.heappop(self._sleepers)
            assert self._sleepers, "every task waits and none sleeps"
            wake, _, woken = self._sleepers[0]
            if until is not None and wake >= until:
                self.moment = until
                task.cancel()
                return await task
            heapq.heappop(self._sleepers)
            self.moment = max(self.moment, wake)
            woken.set_result(None)
