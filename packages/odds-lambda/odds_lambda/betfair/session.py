"""One logged-in Betfair session shared by every fetch in a process."""

from __future__ import annotations

import asyncio
import weakref
from collections.abc import Awaitable, Callable
from typing import TypeVar

import structlog
from betfairlightweight.exceptions import (
    APIError,
    BetfairError,
    InvalidResponse,
    StatusCodeError,
)

from odds_lambda.betfair.client import BetfairExchangeClient

logger = structlog.get_logger()

T = TypeVar("T")

LOGIN_ATTEMPTS = 4
LOGIN_BACKOFF_SECONDS = 5.0

# Betfair rejects a request on an expired or logged-out session with one of these codes.
_REJECTED_SESSION_CODES = frozenset({"INVALID_SESSION_INFORMATION", "NO_SESSION"})

# Failures of the request itself; a LoginError (bad credentials, locked account) is not retried.
_TRANSIENT_LOGIN_ERRORS = (APIError, StatusCodeError, InvalidResponse)


class BetfairLoginFailed(Exception):
    """No session could be opened, so no fetch ran."""


def is_session_rejected(error: BaseException) -> bool:
    """Whether Betfair refused a request because the session is no longer valid."""
    if not isinstance(error, APIError) or not isinstance(error.response, dict):
        return False
    data = (error.response.get("error") or {}).get("data") or {}
    code = (data.get("APINGException") or {}).get("errorCode")
    return code in _REJECTED_SESSION_CODES


class BetfairSession:
    """Logs in once, refreshes with keep-alive, and logs in again only when the session lapses."""

    def __init__(
        self,
        client: BetfairExchangeClient,
        *,
        login_attempts: int = LOGIN_ATTEMPTS,
        backoff_seconds: float = LOGIN_BACKOFF_SECONDS,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client
        self._login_attempts = login_attempts
        self._backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._login_failures = 0
        self._last_login_error: BetfairError | None = None

    async def run(self, fetch: Callable[[BetfairExchangeClient], Awaitable[T]]) -> T:
        """Run ``fetch`` on a logged-in client, logging in again once if Betfair rejects the session.

        Raises ``BetfairLoginFailed`` when no session can be opened.
        """
        try:
            return await self._fetch(fetch)
        except APIError as e:
            if not is_session_rejected(e):
                raise
        return await self._fetch(fetch)

    async def _fetch(self, fetch: Callable[[BetfairExchangeClient], Awaitable[T]]) -> T:
        token = await self._acquire()
        try:
            return await fetch(self._client)
        except APIError as e:
            if is_session_rejected(e):
                logger.warning("betfair_session_rejected")
                self._invalidate(token)
            raise

    async def _acquire(self) -> str:
        failures_before = self._login_failures
        async with self._lock:
            trading = self._client.trading
            if trading.session_token is not None and trading.session_expired:
                try:
                    await asyncio.to_thread(self._client.keep_alive)
                    logger.info("betfair_session_kept_alive")
                except BetfairError as e:
                    logger.warning("betfair_keep_alive_failed", error=str(e))
                    trading.client_logout()
            if trading.session_token is None:
                # Runs queued behind a login that just failed fail with it rather than each
                # spending a full retry cycle in turn.
                if self._login_failures > failures_before:
                    raise BetfairLoginFailed(
                        f"Betfair login failed while this run waited for it: {self._last_login_error}"
                    ) from self._last_login_error
                try:
                    await self._login()
                except BetfairError as e:
                    self._login_failures += 1
                    self._last_login_error = e
                    raise BetfairLoginFailed(str(e)) from e
            token = trading.session_token
            if token is None:
                raise BetfairLoginFailed("Betfair login returned no session token")
            return token

    def _invalidate(self, token: str) -> None:
        # A concurrent fetch may already have replaced the rejected token with a fresh one.
        if self._client.trading.session_token == token:
            self._client.trading.client_logout()

    async def _login(self) -> None:
        for attempt in range(1, self._login_attempts + 1):
            try:
                await asyncio.to_thread(self._client.login)
                return
            except _TRANSIENT_LOGIN_ERRORS as e:
                if attempt == self._login_attempts:
                    raise
                delay = self._backoff_seconds * 2 ** (attempt - 1)
                logger.warning(
                    "betfair_login_retry", attempt=attempt, retry_in_seconds=delay, error=str(e)
                )
                await self._sleep(delay)


_Credentials = tuple[str, str, str, str | None, str | None]
_sessions: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[_Credentials, BetfairSession]
] = weakref.WeakKeyDictionary()


def shared_session(
    *,
    username: str,
    password: str,
    app_key: str,
    cert_file: str | None = None,
    cert_key: str | None = None,
) -> BetfairSession:
    """Return the event loop's session for these credentials, creating it on first use."""
    by_credentials = _sessions.setdefault(asyncio.get_running_loop(), {})
    key: _Credentials = (username, password, app_key, cert_file, cert_key)
    session = by_credentials.get(key)
    if session is None:
        session = BetfairSession(
            BetfairExchangeClient(
                username=username,
                password=password,
                app_key=app_key,
                cert_file=cert_file,
                cert_key=cert_key,
            )
        )
        by_credentials[key] = session
    return session
