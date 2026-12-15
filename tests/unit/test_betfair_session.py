"""Unit tests for the process-wide Betfair session."""

from __future__ import annotations

import asyncio
import time
import weakref
from typing import Any

import pytest
from betfairlightweight.exceptions import APIError, LoginError
from odds_lambda.betfair.client import (
    LOGIN_CONNECT_TIMEOUT_SECONDS,
    LOGIN_READ_TIMEOUT_SECONDS,
    BetfairExchangeClient,
)
from odds_lambda.betfair.session import BetfairLoginFailed, BetfairSession, shared_session


def _timeout() -> APIError:
    return APIError(None, exception=TimeoutError("connect timeout=3.05"))


def _rejected() -> APIError:
    return APIError(
        {"error": {"code": -32099, "data": {"APINGException": {"errorCode": "NO_SESSION"}}}},
        "SportsAPING/v1.0/listEvents",
    )


class FakeClient(BetfairExchangeClient):
    """A client whose login and keep-alive set the session token without calling Betfair."""

    def __init__(self, login_errors: list[Exception] | None = None) -> None:
        super().__init__(username="u", password="p", app_key="k", cert_file="c", cert_key="k")
        self.login_errors = list(login_errors or [])
        self.logins = 0
        self.keep_alives = 0
        self.keep_alive_error: Exception | None = None

    def login(self) -> None:
        self.logins += 1
        if self.login_errors:
            raise self.login_errors.pop(0)
        self.trading.set_session_token(f"token-{self.logins}")

    def keep_alive(self) -> None:
        self.keep_alives += 1
        if self.keep_alive_error is not None:
            raise self.keep_alive_error
        self.trading.set_session_token(self.trading.session_token)


class _Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


@pytest.fixture
def sleeps() -> _Sleeps:
    return _Sleeps()


def _session(client: FakeClient, sleeps: _Sleeps) -> BetfairSession:
    return BetfairSession(client, login_attempts=3, backoff_seconds=5.0, sleep=sleeps)


async def _token(client: BetfairExchangeClient) -> str | None:
    return client.trading.session_token


class TestSessionReuse:
    async def test_two_fetches_share_one_login(self, sleeps: _Sleeps) -> None:
        client = FakeClient()
        session = _session(client, sleeps)

        first = await session.run(_token)
        second = await session.run(_token)

        assert client.logins == 1
        assert first == second == "token-1"
        assert client.keep_alives == 0

    async def test_concurrent_fetches_log_in_once(self, sleeps: _Sleeps) -> None:
        client = FakeClient()
        session = _session(client, sleeps)

        await asyncio.gather(*(session.run(_token) for _ in range(6)))

        assert client.logins == 1

    async def test_a_session_past_half_its_lifetime_is_kept_alive(self, sleeps: _Sleeps) -> None:
        client = FakeClient()
        session = _session(client, sleeps)
        await session.run(_token)
        client.trading._login_time = time.time() - client.trading.session_timeout

        await session.run(_token)

        assert client.keep_alives == 1
        assert client.logins == 1
        assert not client.trading.session_expired


class TestLoginAgain:
    async def test_an_expired_session_that_keep_alive_cannot_refresh_logs_in_again(
        self, sleeps: _Sleeps
    ) -> None:
        client = FakeClient()
        session = _session(client, sleeps)
        await session.run(_token)
        client.trading._login_time = time.time() - client.trading.session_timeout
        client.keep_alive_error = _timeout()

        token = await session.run(_token)

        assert client.logins == 2
        assert token == "token-2"

    async def test_a_rejected_session_logs_in_again_and_repeats_the_fetch(
        self, sleeps: _Sleeps
    ) -> None:
        client = FakeClient()
        session = _session(client, sleeps)
        await session.run(_token)
        tokens: list[str | None] = []

        async def fetch(c: BetfairExchangeClient) -> str | None:
            tokens.append(c.trading.session_token)
            if len(tokens) == 1:
                raise _rejected()
            return c.trading.session_token

        assert await session.run(fetch) == "token-2"
        assert tokens == ["token-1", "token-2"]
        assert client.logins == 2

    async def test_a_second_rejection_is_raised_and_drops_the_rejected_token(
        self, sleeps: _Sleeps
    ) -> None:
        client = FakeClient()
        session = _session(client, sleeps)

        async def fetch(c: BetfairExchangeClient) -> Any:
            raise _rejected()

        with pytest.raises(APIError):
            await session.run(fetch)
        assert client.logins == 2
        assert client.trading.session_token is None

    async def test_a_failure_other_than_rejection_is_raised_without_logging_in_again(
        self, sleeps: _Sleeps
    ) -> None:
        client = FakeClient()
        session = _session(client, sleeps)

        async def fetch(c: BetfairExchangeClient) -> Any:
            raise _timeout()

        with pytest.raises(APIError):
            await session.run(fetch)
        assert client.logins == 1


class TestLoginRetry:
    async def test_a_timed_out_login_is_retried_with_backoff(self, sleeps: _Sleeps) -> None:
        client = FakeClient(login_errors=[_timeout(), _timeout()])
        session = _session(client, sleeps)

        assert await session.run(_token) == "token-3"
        assert sleeps.delays == [5.0, 10.0]

    async def test_a_login_failing_every_attempt_raises(self, sleeps: _Sleeps) -> None:
        client = FakeClient(login_errors=[_timeout()] * 3)
        session = _session(client, sleeps)

        with pytest.raises(BetfairLoginFailed):
            await session.run(_token)
        assert client.logins == 3
        assert sleeps.delays == [5.0, 10.0]

    async def test_runs_queued_behind_a_failed_login_fail_with_it(self, sleeps: _Sleeps) -> None:
        client = FakeClient(login_errors=[_timeout()] * 3)
        session = _session(client, sleeps)

        results = await asyncio.gather(
            *(session.run(_token) for _ in range(3)), return_exceptions=True
        )

        assert all(isinstance(r, BetfairLoginFailed) for r in results)
        assert client.logins == 3

    async def test_a_run_after_a_failed_login_tries_again(self, sleeps: _Sleeps) -> None:
        client = FakeClient(login_errors=[_timeout()] * 3)
        session = _session(client, sleeps)
        with pytest.raises(BetfairLoginFailed):
            await session.run(_token)

        assert await session.run(_token) == "token-4"

    async def test_a_refused_login_is_not_retried(self, sleeps: _Sleeps) -> None:
        client = FakeClient(
            login_errors=[LoginError({"loginStatus": "INVALID_USERNAME_OR_PASSWORD"})]
        )
        session = _session(client, sleeps)

        with pytest.raises(BetfairLoginFailed):
            await session.run(_token)
        assert client.logins == 1
        assert sleeps.delays == []


class TestSharedSession:
    async def test_the_same_credentials_get_the_same_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("odds_lambda.betfair.session._sessions", weakref.WeakKeyDictionary())
        kwargs: dict[str, Any] = {"username": "u", "password": "p", "app_key": "k"}

        assert shared_session(**kwargs) is shared_session(**kwargs)
        assert shared_session(**kwargs) is not shared_session(**{**kwargs, "app_key": "other"})


class TestLoginTimeouts:
    def test_login_and_keep_alive_wait_longer_than_the_library_default(self) -> None:
        trading = BetfairExchangeClient(username="u", password="p", app_key="k").trading

        for endpoint in (trading.login, trading.login_interactive, trading.keep_alive):
            assert endpoint.connect_timeout == LOGIN_CONNECT_TIMEOUT_SECONDS
            assert endpoint.read_timeout == LOGIN_READ_TIMEOUT_SECONDS
