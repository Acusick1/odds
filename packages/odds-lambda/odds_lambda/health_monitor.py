"""
System health monitoring with automated checks and alerting.

This module implements proactive health monitoring to detect:
- Stale data (no recent fetches)
- Low API quota
- Data quality degradation
- Database connectivity issues

Stale data is detected via OddsSnapshot recency; other checks use OddsReader.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import NamedTuple, Protocol

import structlog
from odds_core.alerts import job_outage_alerted_at, send_recorded_alert
from odds_core.bet_models import Bet
from odds_core.candidate_registry_models import CandidateRegistryCheck
from odds_core.close import (
    CLOSES,
    LIVE_CLOSE_WINDOW,
    CloseKind,
    close_status,
    live_close_quotes,
)
from odds_core.config import Settings, get_settings
from odds_core.database import async_session_maker
from odds_core.job_run_models import JobRun
from odds_core.market_prices import THREE_WAY_MARKET, TOTALS_MARKET
from odds_core.models import (
    AlertHistory,
    DataQualityLog,
    Event,
    EventExternalId,
    EventStatus,
    HealthCheckAcknowledgement,
    OddsSnapshot,
)
from odds_core.vocabulary import HealthCheck, Market, Source
from pydantic import BaseModel
from sqlalchemy import Connection, delete, func, select, text
from sqlalchemy import event as sa_event
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, SessionTransaction

from odds_lambda import candidate_registry_checks
from odds_lambda.health_readers import (
    DeadChain,
    Freshness,
    dead_chains,
    heartbeat_expectations,
    heartbeat_late,
    last_heartbeats,
    read_wal_archiving,
    source_freshness,
)
from odds_lambda.mlb_game_resolver import MLB_SPORT_KEY
from odds_lambda.oddsportal_leagues import LEAGUE_SPECS
from odds_lambda.price_rows import RowIssueType
from odds_lambda.scheduling.backends.base import ScheduledJob
from odds_lambda.scheduling.jobs import (
    expected_compound_job_names,
    resolve_target_sports,
)
from odds_lambda.storage.event_merge import EventMerger
from odds_lambda.storage.unsettled_events import find_unsettled_events

logger = structlog.get_logger()

# Football leagues where a home and away pair meets once a season. The Championship's
# play-off semi-finals repeat league pairings, so it is checked for twins only.
LEAGUE_SPORTS: tuple[str, ...] = (
    "soccer_epl",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
    "soccer_france_ligue_one",
)
# The jobs that give a league's events their final result, for the leagues the OddsPortal collector
# does not settle. A league whose jobs this host does not run is not checked for unsettled events.
SETTLING_JOBS: Mapping[str, tuple[str, ...]] = {
    "baseball_mlb": ("fetch-mlb-results",),
    "basketball_nba": ("fetch-espn-games",),
}
UNSETTLED_AGE = timedelta(hours=24)
EVENT_IDS_SHOWN = 10
UNSETTLED_ALERT_MINUTES = 24 * 60
GAME_PK_GRACE = timedelta(hours=24)
GAME_PK_ALERT_INTERVAL = timedelta(hours=24)
# How long job runs are kept before the health check purges them.
JOB_RUN_RETENTION = timedelta(days=30)
# A health query slower than this has outgrown its table: it fails the check, which alerts.
STATEMENT_TIMEOUT = timedelta(seconds=60)
# The sports whose three-way market closes at the live Betfair price.
BETFAIR_CLOSE_SPORTS: tuple[str, ...] = tuple(
    sport
    for (sport, market), spec in CLOSES.items()
    if market is Market.ONE_X_TWO and spec is not None
)
BETFAIR_CLOSE_JOB = "fetch-betfair-exchange"
BETFAIR_HISTORY_WINDOW = timedelta(hours=72)
BETFAIR_CLOSE_ALERT_TYPE = "missing_betfair_close"
RUN_CANDIDATES_JOB = "run-candidates"
CHECK_HEALTH_JOB = "check-health"
# How far back the unmatched-outcome check reads a source's row issues.
UNMATCHED_LOOKBACK = timedelta(hours=72)
UNMATCHED_ALERT_TYPE = "unmatched_outcomes"
WAL_ARCHIVING_ALERT_TYPE = "wal_archiving"


class ScheduleReader(Protocol):
    async def get_scheduled_jobs(self) -> list[ScheduledJob]: ...

    async def get_outstanding_job_names(self) -> set[str]: ...


@dataclass(frozen=True, slots=True)
class StaleSource:
    """A collection source that has written no rows of one market for longer than its cadence
    allows."""

    source: str
    sport_key: str
    market: Market
    last_snapshot: datetime
    active_hours: float
    threshold_hours: float

    @property
    def alert_type(self) -> str:
        return f"stale_data:{self.source}:{self.sport_key}:{self.market}"

    def describe(self) -> str:
        return (
            f"{self.source} has written no {self.sport_key} {self.market} snapshot in "
            f"{self.active_hours:.1f} active hours (threshold: {self.threshold_hours:.1f}h, "
            f"last: {self.last_snapshot.isoformat()})"
        )


@dataclass(frozen=True, slots=True)
class MissingBetfairClose:
    """A played football event with no live Betfair close in the window before kick-off: on
    the three-way market, or on the line of a totals bet."""

    event_id: int
    sport_key: str
    home_team: str
    away_team: str
    commence_time: datetime
    totals_lines: tuple[float, ...] = ()
    three_way: bool = True

    def describe(self) -> str:
        missing = ["1x2"] if self.three_way else []
        missing += [f"totals {line:g}" for line in self.totals_lines]
        return (
            f"{self.sport_key} {self.home_team} v {self.away_team} "
            f"({self.commence_time:%Y-%m-%d %H:%M} UTC, {self.event_id}; no close on "
            f"{', '.join(missing)})"
        )


@dataclass(frozen=True, slots=True)
class PersistentUnmatchedOutcome:
    """An upcoming event whose last two scrapes by one source each left the same outcome names
    unmatched to its teams, so that source's prices for them are dropped."""

    event_id: int
    sport_key: str
    home_team: str
    away_team: str
    commence_time: datetime
    source: str
    outcome_names: tuple[str, ...]

    def describe(self) -> str:
        return (
            f"{self.source} {self.sport_key} {self.home_team} v {self.away_team} "
            f"({self.commence_time:%Y-%m-%d %H:%M} UTC, {self.event_id}): outcome "
            f"{', '.join(self.outcome_names)} unmatched in its last two scrapes"
        )


class QuotaReading(NamedTuple):
    """The Odds API quota left on one key and the sports that spend it."""

    key_index: int
    sports: tuple[str, ...]
    remaining: int
    limit: int
    fraction: float


class HealthMetrics(BaseModel):
    """Health check metrics."""

    hours_since_last_fetch: float | None
    api_quota_by_key: dict[int, int]
    data_quality_errors_24h: int


class HealthStatus(BaseModel):
    """Health check result."""

    timestamp: datetime
    overall_healthy: bool
    metrics: HealthMetrics
    alerts_sent: list[str]
    issues_detected: list[str]


class HealthMonitor:
    """Monitors system health and dispatches alerts."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        schedules: ScheduleReader | None = None,
    ):
        """
        Initialize health monitor.

        Args:
            session: Database session
            settings: Application settings
            schedules: Scheduler store to check self-scheduling chains against;
                without one the chain check is skipped
        """
        self.session = session
        self.settings = settings
        self.schedules = schedules

    async def _send_alert(
        self,
        alert_type: str,
        severity: str,
        message: str,
        context: dict | None = None,
        every: timedelta | None = None,
    ) -> bool:
        """Send via ``odds_core.alerts.send_recorded_alert``, default interval ``stale_reminder_minutes``."""
        if not self.settings.alerts_deliverable:
            logger.debug("alert_skipped_disabled", alert_type=alert_type)
            return False
        return await send_recorded_alert(
            alert_type,
            severity,
            message,
            every=every or timedelta(minutes=self.settings.alerts.stale_reminder_minutes),
            context=context,
            session=self.session,
        )

    async def _get_hours_since_latest_snapshot(self) -> float | None:
        """Query hours since the most recent OddsSnapshot, or None if empty."""
        query = select(func.max(OddsSnapshot.snapshot_time))
        result = await self.session.execute(query)
        latest_snapshot_time = result.scalar_one_or_none()
        if latest_snapshot_time is None:
            return None
        return (datetime.now(UTC) - latest_snapshot_time).total_seconds() / 3600

    async def _job_is_failing(self, job_name: str, now: datetime) -> bool:
        """Whether ``job_name`` is in an outage whose latest failure alert is recent.

        The outage is the one ``odds_core.alerts.job_outage_alerted_at`` defines. Its
        failure rows are written once per reminder interval, so a row up to two
        intervals old still means the job is failing.
        """
        alerted = await job_outage_alerted_at(job_name, session=self.session)
        reminder = timedelta(minutes=self.settings.alerts.stale_reminder_minutes)
        return alerted is not None and alerted > now - 2 * reminder

    async def check_stale_sources(self, now: datetime | None = None) -> list[StaleSource]:
        """Find sources that stopped writing a market while games they should price are
        scheduled: the ``Freshness.STALE`` markets of ``odds_lambda.health_readers.source_freshness``.

        International breaks, off-seasons and jobs that were never enabled raise nothing. A
        source whose job is already failing is left to that job's own alert.
        """
        moment = now or datetime.now(UTC)
        stale: list[StaleSource] = []
        for found in await source_freshness(self.session, self.settings, moment):
            if found.status is Freshness.UNKNOWN:
                logger.info(
                    "stale_check_no_history",
                    source=found.source_key,
                    sport=found.sport_key,
                    market=found.market,
                )
                continue
            if found.status is not Freshness.STALE:
                continue
            assert found.last_snapshot is not None
            assert found.active_hours is not None and found.threshold_hours is not None
            if await self._job_is_failing(found.job_name, moment):
                logger.info(
                    "stale_source_job_failing",
                    source=found.source_key,
                    sport=found.sport_key,
                    market=found.market,
                )
                continue
            stale.append(
                StaleSource(
                    source=found.source_key,
                    sport_key=found.sport_key,
                    market=found.market,
                    last_snapshot=found.last_snapshot,
                    active_hours=found.active_hours,
                    threshold_hours=found.threshold_hours,
                )
            )
        return stale

    async def check_missing_betfair_closes(
        self, now: datetime | None = None
    ) -> list[MissingBetfairClose]:
        """Find recent events of ``BETFAIR_CLOSE_SPORTS`` whose ADR-0012 live Betfair close
        was never collected.

        An event is checked from its kick-off until ``betfair_close_lookback_hours``
        later, when the Betfair job is bootstrapped for its sport and has written snapshots
        of that sport before. It is skipped when its status is postponed or cancelled, or when it
        has no live Betfair snapshot in the ``BETFAIR_HISTORY_WINDOW`` before
        kick-off (a ghost, a twin that carries the prices, or an unannounced
        postponement). It is missing when ``odds_core.close.close_status`` over its
        ``live_close_quotes`` is not ``CloseKind.LIVE``: it has no live close, the close the
        candidate report scores against. Events already named in an alert inside the
        lookback are not reported again.
        """
        moment = now or datetime.now(UTC)
        if (
            not self.settings.betfair.enabled
            or BETFAIR_CLOSE_JOB not in self.settings.scheduler.bootstrap_jobs
        ):
            return []
        targets = resolve_target_sports(BETFAIR_CLOSE_JOB, self.settings.data_collection.sports)
        sports: list[str] = []
        for sport in BETFAIR_CLOSE_SPORTS:
            if sport not in targets:
                continue
            betfair_history = (
                await self.session.execute(
                    select(OddsSnapshot.id)
                    .join(Event, Event.id == OddsSnapshot.event_id)  # type: ignore[arg-type]
                    .where(Event.sport_key == sport, OddsSnapshot.source == Source.BETFAIR)
                    .limit(1)
                )
            ).first()
            if betfair_history is None:
                logger.info("betfair_close_no_history", sport=sport)
                continue
            sports.append(sport)
        if not sports:
            return []
        lookback = timedelta(hours=self.settings.alerts.betfair_close_lookback_hours)
        events = (
            (
                await self.session.execute(
                    select(Event)
                    .where(
                        Event.sport_key.in_(sports),  # type: ignore[attr-defined]
                        Event.commence_time <= moment,
                        Event.commence_time > moment - lookback,
                        Event.status.notin_((EventStatus.POSTPONED, EventStatus.CANCELLED)),  # type: ignore[attr-defined]
                    )
                    .order_by(Event.commence_time)
                )
            )
            .scalars()
            .all()
        )
        already_alerted = await self._event_ids_alerted(BETFAIR_CLOSE_ALERT_TYPE, moment - lookback)
        bet_lines = (
            await self.session.execute(
                select(Bet.event_id, Bet.line)
                .where(
                    Bet.event_id.in_([e.id for e in events]),  # type: ignore[attr-defined]
                    Bet.market == TOTALS_MARKET,
                    Bet.line.is_not(None),  # type: ignore[union-attr]
                )
                .distinct()
                .order_by(Bet.event_id, Bet.line)
            )
        ).all()
        totals_lines: dict[str, list[float]] = {}
        for event_id, line in bet_lines:
            totals_lines.setdefault(event_id, []).append(line)
        missing: list[MissingBetfairClose] = []
        for event in events:
            if event.id in already_alerted:
                continue
            kickoff = event.commence_time
            betfair_before = (
                await self.session.execute(
                    select(OddsSnapshot.id)
                    .where(
                        OddsSnapshot.event_id == event.id,
                        OddsSnapshot.source == Source.BETFAIR,
                        OddsSnapshot.snapshot_time >= kickoff - BETFAIR_HISTORY_WINDOW,
                        OddsSnapshot.snapshot_time <= kickoff,
                    )
                    .limit(1)
                )
            ).first()
            if betfair_before is None:
                continue
            closes = await live_close_quotes(self.session, [event.id], THREE_WAY_MARKET)
            three_way_missing = (
                close_status(closes, kickoff, event.sport_key, THREE_WAY_MARKET, moment).kind
                is not CloseKind.LIVE
            )
            totals_closes = await live_close_quotes(self.session, [event.id], TOTALS_MARKET)
            totals_missing = tuple(
                line
                for line in totals_lines.get(event.id, [])
                if close_status(
                    totals_closes, kickoff, event.sport_key, TOTALS_MARKET, moment, line=line
                ).kind
                is not CloseKind.LIVE
            )
            if not three_way_missing and not totals_missing:
                continue
            missing.append(
                MissingBetfairClose(
                    event_id=event.id,
                    sport_key=event.sport_key,
                    home_team=event.home_team,
                    away_team=event.away_team,
                    commence_time=kickoff,
                    totals_lines=totals_missing,
                    three_way=three_way_missing,
                )
            )
        return missing

    async def _event_ids_alerted(self, alert_type: str, since: datetime) -> set[int]:
        contexts = (
            await self.session.execute(
                select(AlertHistory.context).where(
                    AlertHistory.alert_type == alert_type, AlertHistory.sent_at >= since
                )
            )
        ).scalars()
        return {
            event_id for context in contexts for event_id in (context or {}).get("event_ids", [])
        }

    async def check_candidate_registry(self) -> list[CandidateRegistryCheck]:
        """The leagues whose latest run-candidates run skipped an invalid candidate or could
        not read the registry, among the leagues the bootstrapped job runs for."""
        if RUN_CANDIDATES_JOB not in self.settings.scheduler.bootstrap_jobs:
            return []
        sports = resolve_target_sports(RUN_CANDIDATES_JOB, self.settings.data_collection.sports)
        return await candidate_registry_checks.failed_registry_checks(self.session, sports)

    async def check_persistent_unmatched_outcomes(
        self, now: datetime | None = None
    ) -> list[PersistentUnmatchedOutcome]:
        """Upcoming events where a source's two latest scrapes both logged the same
        ``unmatched_outcome`` row issue.

        A scrape is a distinct ``snapshot_time`` of the source's snapshots of the event; the
        issues are those logged in the ``UNMATCHED_LOOKBACK`` with that ``snapshot_time`` in
        their context. A scrape that matches the name clears it, and so does kick-off.
        """
        moment = now or datetime.now(UTC)
        rows = await self.session.execute(
            select(Event, DataQualityLog.raw_data)
            .join(Event, Event.id == DataQualityLog.event_id)  # type: ignore[arg-type]
            .where(
                DataQualityLog.issue_type == RowIssueType.UNMATCHED_OUTCOME.value,
                DataQualityLog.created_at >= moment - UNMATCHED_LOOKBACK,  # type: ignore[operator]
                Event.commence_time > moment,
            )
        )
        names: dict[tuple[int, str], dict[datetime, set[str]]] = {}
        events: dict[int, Event] = {}
        for event, context in rows.tuples():
            source = (context or {}).get("source")
            scraped = (context or {}).get("snapshot_time")
            if source is None or scraped is None:
                continue
            events[event.id] = event
            by_scrape = names.setdefault((event.id, source), {})
            by_scrape.setdefault(datetime.fromisoformat(scraped), set()).add(
                str(context.get("outcome_name"))
            )

        found: list[PersistentUnmatchedOutcome] = []
        for (event_id, source), by_scrape in sorted(names.items()):
            latest = (
                (
                    await self.session.execute(
                        select(OddsSnapshot.snapshot_time)
                        .where(OddsSnapshot.event_id == event_id, OddsSnapshot.source == source)
                        .distinct()
                        .order_by(OddsSnapshot.snapshot_time.desc())  # type: ignore[attr-defined]
                        .limit(2)
                    )
                )
                .scalars()
                .all()
            )
            if len(latest) < 2:
                continue
            persistent = by_scrape.get(latest[0], set()) & by_scrape.get(latest[1], set())
            if not persistent:
                continue
            event = events[event_id]
            found.append(
                PersistentUnmatchedOutcome(
                    event_id=event_id,
                    sport_key=event.sport_key,
                    home_team=event.home_team,
                    away_team=event.away_team,
                    commence_time=event.commence_time,
                    source=source,
                    outcome_names=tuple(sorted(persistent)),
                )
            )
        return found

    async def check_api_quota(self) -> list[QuotaReading]:
        """
        Each key's balance as a fraction of the key's plan (used plus remaining from the newest
        reading), lowest first.

        A key no sport has recorded a quota for in the last month has no reading, and two sports
        sharing a key give one reading.
        """
        from odds_lambda.storage.readers import OddsReader

        quotas = await OddsReader(self.session).get_latest_quota_by_key(self.settings.api)
        readings = [
            QuotaReading(index, quota.sports, quota.remaining, quota.limit, quota.fraction)
            for index, quota in quotas.items()
        ]
        return sorted(readings, key=lambda reading: reading.fraction)

    async def check_data_quality(self) -> tuple[bool, int]:
        """
        Check data quality error rate.

        Returns:
            (is_healthy, error_count_24h)
        """
        from odds_lambda.storage.readers import OddsReader

        reader = OddsReader(self.session)

        # Get error/critical quality logs from last 24h
        start_time = datetime.now(UTC) - timedelta(hours=24)
        error_logs = await reader.get_data_quality_logs(
            severity="error",
            start_time=start_time,
            limit=1000,
        )

        critical_logs = await reader.get_data_quality_logs(
            severity="critical",
            start_time=start_time,
            limit=1000,
        )

        total_errors = len(error_logs) + len(critical_logs)

        # Check against configurable threshold (default: 10 errors per 24h)
        threshold = self.settings.alerts.data_quality_error_threshold
        is_healthy = total_errors < threshold

        return is_healthy, total_errors

    async def find_mlb_events_without_game_pk(self, now: datetime) -> list[int]:
        """MLB events created over ``GAME_PK_GRACE`` ago with no ``gamePk`` (``mlb_stats_api``
        external id) and no ``missing_mlb_game_pk`` acknowledgement (``mark_unmatched``).

        Only events created since the earliest event that holds a ``gamePk`` count, so events
        stored before the live jobs assigned ``gamePk``s are left out.
        """
        holds_game_pk = (
            select(EventExternalId.event_id)
            .where(
                EventExternalId.event_id == Event.id,
                EventExternalId.source == Source.MLB_STATS_API,
            )
            .exists()
        )
        acknowledged = (
            select(HealthCheckAcknowledgement.event_id)
            .where(
                HealthCheckAcknowledgement.event_id == Event.id,
                HealthCheckAcknowledgement.check_name == HealthCheck.MISSING_MLB_GAME_PK,
            )
            .exists()
        )
        first_assigned = select(func.min(Event.created_at)).where(holds_game_pk).scalar_subquery()
        result = await self.session.execute(
            select(Event.id)
            .where(
                Event.sport_key == MLB_SPORT_KEY,
                ~holds_game_pk,
                ~acknowledged,
                Event.created_at < now - GAME_PK_GRACE,
                Event.created_at >= first_assigned,
            )
            .order_by(Event.created_at, Event.id)
        )
        return list(result.scalars().all())

    async def check_event_identity(self, now: datetime | None = None) -> list[str]:
        """
        Check that each match is one event and that MLB events carry their ``gamePk``.

        Each issue names its sport and is alerted separately; none merges anything.
        Run ``odds events merge-twins --sport <sport> --apply`` for twins.

        Returns:
            Issue descriptions, empty when healthy.
        """
        moment = now or datetime.now(UTC)
        merger = EventMerger(self.session)
        issues: list[str] = []

        twins = Counter(group[0].sport_key for group in await merger.find_twin_groups())
        for sport, count in sorted(twins.items()):
            issues.append(f"{count} {sport} matches stored as more than one event")
            await self._send_alert(
                alert_type=f"duplicate_events:{sport}",
                severity="warning",
                message=f"⚠️ {count} {sport} matches stored as more than one event; "
                f"run `odds events merge-twins --sport {sport} --apply`",
                context={"sport_key": sport, "twin_matches": count},
            )

        for sport in LEAGUE_SPORTS:
            repeated = len(await merger.find_repeated_games(sport))
            if repeated:
                issues.append(f"{repeated} {sport} games stored twice in one season")
                await self._send_alert(
                    alert_type=f"repeated_games:{sport}",
                    severity="warning",
                    message=f"⚠️ {repeated} {sport} games stored twice in one season "
                    "(a rescheduled match under a second id)",
                    context={"sport_key": sport, "repeated_games": repeated},
                )

        missing = await self.find_mlb_events_without_game_pk(moment)
        if missing:
            shown = ", ".join(str(i) for i in missing[:EVENT_IDS_SHOWN])
            more = (
                f" and {len(missing) - EVENT_IDS_SHOWN} more"
                if len(missing) > EVENT_IDS_SHOWN
                else ""
            )
            issue = f"{len(missing)} {MLB_SPORT_KEY} events have no gamePk: {shown}{more}"
            issues.append(issue)
            await self._send_alert(
                alert_type=f"missing_game_pk:{MLB_SPORT_KEY}",
                severity="warning",
                message=f"⚠️ {issue}",
                context={"sport_key": MLB_SPORT_KEY, "event_ids": missing},
                every=GAME_PK_ALERT_INTERVAL,
            )

        return issues

    async def check_unsettled_events(self, now: datetime) -> list[str]:
        """
        Check that no league event stays pending long after kick-off.

        Alerts per configured sport the OddsPortal collector settles, and per sport with a
        bootstrapped job in ``SETTLING_JOBS``, at most once a day, naming the
        events of the current season still SCHEDULED or LIVE more than
        ``UNSETTLED_AGE`` after kick-off.

        Returns:
            Issue descriptions, empty when healthy.
        """
        issues: list[str] = []
        bootstrapped = set(self.settings.scheduler.bootstrap_jobs)
        configured = self.settings.data_collection.sports
        settled: list[str] = [
            spec.sport_key
            for spec in LEAGUE_SPECS
            if spec.settled_here and spec.sport_key in configured
        ] + [sport for sport, jobs in SETTLING_JOBS.items() if not bootstrapped.isdisjoint(jobs)]
        for sport in settled:
            events = await find_unsettled_events(self.session, sport, UNSETTLED_AGE, now)
            if not events:
                continue
            ids = [event.id for event in events]
            shown = ", ".join(str(i) for i in ids[:EVENT_IDS_SHOWN])
            more = f" and {len(ids) - EVENT_IDS_SHOWN} more" if len(ids) > EVENT_IDS_SHOWN else ""
            issue = f"{len(ids)} {sport} events unsettled over 24 h after kick-off: {shown}{more}"
            issues.append(issue)
            await self._send_alert(
                alert_type=f"unsettled_events:{sport}",
                severity="warning",
                message=f"⚠️ {issue}",
                context={"sport_key": sport, "event_ids": ids},
                every=timedelta(minutes=UNSETTLED_ALERT_MINUTES),
            )
        return issues

    async def check_job_heartbeats(self) -> list[str]:
        """Check that active jobs have reported heartbeats recently.

        Expectations come from ``odds_lambda.health_readers.heartbeat_expectations``.

        Returns:
            List of issue descriptions for jobs that missed their window.
        """
        expectations = heartbeat_expectations(self.settings)
        issues: list[str] = []
        now = datetime.now(UTC)

        beats = await last_heartbeats(self.session, list(expectations))
        for job_name, max_hours in expectations.items():
            last_beat = beats.get(job_name)

            if last_beat is None:
                # No heartbeat history — job hasn't run since monitoring was
                # deployed.  Log but don't alert to avoid noise on first deploy.
                logger.info("heartbeat_no_history", job=job_name)
                continue

            if heartbeat_late(last_beat, max_hours, now):
                hours_ago = f"{(now - last_beat).total_seconds() / 3600:.1f}h ago"
                issue = (
                    f"Job {job_name} has not completed "
                    f"(last: {hours_ago}, expected every {max_hours:.0f}h)"
                )
                issues.append(issue)

                await self._send_alert(
                    alert_type=f"missing_heartbeat:{job_name}",
                    severity="warning",
                    message=f"⚠️ {issue}",
                )

        return issues

    async def check_schedule_chains(self, now: datetime | None = None) -> list[DeadChain]:
        """Bootstrapped self-scheduling jobs whose chain has ended or stalled."""
        if self.schedules is None:
            return []
        now = now or datetime.now(UTC)
        expected = expected_compound_job_names(
            self.settings.scheduler.bootstrap_jobs, self.settings.data_collection.sports
        ) - {CHECK_HEALTH_JOB}  # Running now, it books its next run only when it ends.
        next_runs = {
            job.job_name: job.next_run_time for job in await self.schedules.get_scheduled_jobs()
        }
        outstanding = await self.schedules.get_outstanding_job_names()

        return dead_chains(expected, next_runs, outstanding, self.settings, now)

    async def check_wal_archiving(self, now: datetime) -> str | None:
        """Why production's WAL is not reaching the backup repository, or ``None``."""
        archiving = await read_wal_archiving(self.session)
        return archiving.problem(now) if archiving is not None else None

    async def purge_old_heartbeats(self) -> int:
        """Delete heartbeat rows older than the configured retention period.

        Returns:
            Number of rows deleted.
        """
        cutoff = datetime.now(UTC) - timedelta(days=self.settings.alerts.heartbeat_retention_days)
        result = await self.session.execute(
            delete(AlertHistory).where(
                AlertHistory.alert_type.startswith("heartbeat:"),
                AlertHistory.sent_at < cutoff,
            )
        )
        deleted = result.rowcount
        if deleted:
            await self.session.commit()
            logger.info("heartbeats_purged", deleted=deleted)
        return deleted

    async def purge_old_job_runs(self) -> int:
        """Delete job runs that started before ``JOB_RUN_RETENTION``; returns how many."""
        cutoff = datetime.now(UTC) - JOB_RUN_RETENTION
        result = await self.session.execute(delete(JobRun).where(JobRun.started_at < cutoff))
        deleted = result.rowcount
        if deleted:
            await self.session.commit()
            logger.info("job_runs_purged", deleted=deleted)
        return deleted

    async def check_system_health(self, now: datetime | None = None) -> HealthStatus:
        """
        Perform comprehensive system health check.

        Checks:
        1. Stale data per source (no rows within the source's cadence while games are scheduled),
           and football events with no live Betfair close
        2. API quota levels
        3. Data quality issues
        4. Job heartbeats (missing completions)
        5. Event identity: twins, repeated games, MLB events without a gamePk
        6. Self-scheduling chains with no run booked or an overdue run
        7. League events unsettled long after kick-off
        8. Candidates the latest run-candidates run of a league skipped as invalid
        9. Outcome names a source left unmatched in its last two scrapes of an event
        10. WAL not reaching the backup repository, on a server that archives it

        Returns:
            HealthStatus with metrics and alerts sent
        """
        logger.info("health_check_started")
        moment = now or datetime.now(UTC)

        issues_detected = []
        alerts_sent = []

        try:
            hours_since_last_fetch = await self._get_hours_since_latest_snapshot()

            # Check 1: Stale data, per source
            for stale in await self.check_stale_sources(moment):
                issue = stale.describe()
                issues_detected.append(issue)

                if await self._send_alert(
                    alert_type=stale.alert_type,
                    severity="critical",
                    message=f"🚨 Stale data: {issue}",
                ):
                    alerts_sent.append(stale.alert_type)

            missing_closes = await self.check_missing_betfair_closes(moment)
            if missing_closes:
                listing = "; ".join(close.describe() for close in missing_closes)
                issue = (
                    f"{len(missing_closes)} events have no live Betfair "
                    f"snapshot within {LIVE_CLOSE_WINDOW} before kick-off: {listing}"
                )
                issues_detected.append(issue)
                if await self._send_alert(
                    alert_type=BETFAIR_CLOSE_ALERT_TYPE,
                    severity="critical",
                    message=f"🚨 {issue}",
                    context={"event_ids": [close.event_id for close in missing_closes]},
                    every=timedelta(0),
                ):
                    alerts_sent.append(BETFAIR_CLOSE_ALERT_TYPE)

            # Check 2: API quota, per key
            quota_readings = await self.check_api_quota()
            for reading in quota_readings:
                percentage_remaining = round(reading.fraction * 100, 1)
                detail = (
                    f"key {reading.key_index} ({', '.join(reading.sports)}): "
                    f"{reading.remaining} of {reading.limit} requests "
                    f"({percentage_remaining}%)"
                )
                context = {
                    "key_index": reading.key_index,
                    "sports": list(reading.sports),
                    "quota_remaining": reading.remaining,
                    "quota_limit": reading.limit,
                    "quota_fraction": reading.fraction,
                }

                if reading.fraction < self.settings.alerts.quota_critical_threshold:
                    issue = f"API quota critical: {detail}"
                    issues_detected.append(issue)
                    alert_type = f"quota_critical:key{reading.key_index}"
                    if await self._send_alert(
                        alert_type=alert_type,
                        severity="critical",
                        message=f"🚨 {issue}",
                        context=context,
                    ):
                        alerts_sent.append(alert_type)

                elif reading.fraction < self.settings.alerts.quota_warning_threshold:
                    issue = f"API quota low: {detail}"
                    issues_detected.append(issue)
                    alert_type = f"quota_low:key{reading.key_index}"
                    if await self._send_alert(
                        alert_type=alert_type,
                        severity="warning",
                        message=f"⚠️ {issue}",
                        context=context,
                    ):
                        alerts_sent.append(alert_type)

            # Check 3: Data quality
            quality_healthy, error_count = await self.check_data_quality()
            if not quality_healthy:
                issue = f"High data quality error rate: {error_count} errors in 24h"
                issues_detected.append(issue)

                if await self._send_alert(
                    alert_type="data_quality_errors",
                    severity="warning",
                    message=f"⚠️ {issue}",
                    context={"error_count_24h": error_count},
                ):
                    alerts_sent.append("data_quality_errors")

            # Check 4: Job heartbeats
            heartbeat_issues = await self.check_job_heartbeats()
            issues_detected.extend(heartbeat_issues)

            # Check 5: One event per match
            issues_detected.extend(await self.check_event_identity(moment))

            # Check 5b: League events settle after kick-off
            issues_detected.extend(await self.check_unsettled_events(moment))

            # Check 6: Self-scheduling chains
            for chain in await self.check_schedule_chains(moment):
                issue = chain.describe()
                issues_detected.append(issue)
                if await self._send_alert(
                    alert_type=chain.alert_type,
                    severity="critical",
                    message=f"🚨 Dead schedule chain: {issue}",
                ):
                    alerts_sent.append(chain.alert_type)

            # Check 8: Candidates the latest run-candidates run skipped
            for check in await self.check_candidate_registry():
                issue = candidate_registry_checks.describe(check)
                issues_detected.append(issue)
                alert = candidate_registry_checks.candidates_alert_type(check)
                if await self._send_alert(
                    alert_type=alert, severity="warning", message=f"⚠️ {issue}"
                ):
                    alerts_sent.append(alert)

            # Check 9: Outcomes a source keeps leaving unmatched
            unmatched = await self.check_persistent_unmatched_outcomes(moment)
            issues_detected.extend(found.describe() for found in unmatched)
            if unmatched:
                shown = "; ".join(found.describe() for found in unmatched[:EVENT_IDS_SHOWN])
                more = (
                    f"; and {len(unmatched) - EVENT_IDS_SHOWN} more"
                    if len(unmatched) > EVENT_IDS_SHOWN
                    else ""
                )
                if await self._send_alert(
                    alert_type=UNMATCHED_ALERT_TYPE,
                    severity="warning",
                    message=f"⚠️ {len(unmatched)} events have prices dropped by an unmatched "
                    f"outcome name: {shown}{more}",
                    context={"event_ids": [found.event_id for found in unmatched]},
                ):
                    alerts_sent.append(UNMATCHED_ALERT_TYPE)

            # Check 10: WAL reaches the backup repository
            if problem := await self.check_wal_archiving(moment):
                issues_detected.append(problem)
                if await self._send_alert(
                    alert_type=WAL_ARCHIVING_ALERT_TYPE,
                    severity="critical",
                    message=f"🚨 {problem}",
                ):
                    alerts_sent.append(WAL_ARCHIVING_ALERT_TYPE)

            # Housekeeping: purge old heartbeat rows and job runs
            await self.purge_old_heartbeats()
            await self.purge_old_job_runs()

            overall_healthy = len(issues_detected) == 0

            logger.info(
                "health_check_completed",
                overall_healthy=overall_healthy,
                issues_count=len(issues_detected),
                alerts_sent_count=len(alerts_sent),
            )

            return HealthStatus(
                timestamp=datetime.now(UTC),
                overall_healthy=overall_healthy,
                metrics=HealthMetrics(
                    hours_since_last_fetch=hours_since_last_fetch,
                    api_quota_by_key={r.key_index: r.remaining for r in quota_readings},
                    data_quality_errors_24h=error_count,
                ),
                alerts_sent=alerts_sent,
                issues_detected=issues_detected,
            )

        except Exception as e:
            logger.error("health_check_failed", error=str(e), exc_info=True)

            # Send critical alert about health check failure
            if self.settings.alerts.alert_enabled:
                # A failed statement aborts the transaction, which the alert's dedup read needs.
                try:
                    await self.session.rollback()
                except Exception:
                    # A dead connection raises here; the session opens a new one for the alert.
                    logger.error("health_check_rollback_failed", exc_info=True)
                try:
                    await self._send_alert(
                        alert_type="health_check_failure",
                        severity="critical",
                        message=f"🚨 Health check failed: {type(e).__name__}: {str(e)}",
                        context={"error_type": type(e).__name__, "error_message": str(e)},
                    )
                except Exception as alert_error:
                    logger.error(
                        "failed_to_send_health_check_failure_alert", error=str(alert_error)
                    )

            # Return unhealthy status
            return HealthStatus(
                timestamp=datetime.now(UTC),
                overall_healthy=False,
                metrics=HealthMetrics(
                    hours_since_last_fetch=None,
                    api_quota_by_key={},
                    data_quality_errors_24h=0,
                ),
                alerts_sent=[],
                issues_detected=[f"Health check failed: {str(e)}"],
            )


def _limit_statements(
    _session: Session, _transaction: SessionTransaction, connection: Connection
) -> None:
    # Per transaction: the check commits part-way, and a setting on the connection would follow
    # it back to the pool.
    milliseconds = STATEMENT_TIMEOUT // timedelta(milliseconds=1)
    connection.execute(text(f"SET LOCAL statement_timeout = {milliseconds}"))


async def check_system_health() -> HealthStatus:
    """
    Standalone health check function for job execution.

    This is the main entry point called by the scheduler.

    Returns:
        HealthStatus with results
    """
    settings = get_settings()
    schedules: ScheduleReader | None = None
    if settings.scheduler.backend == "local":
        from odds_lambda.scheduling.backends.local import LocalSchedulerBackend

        schedules = LocalSchedulerBackend()

    async with async_session_maker() as session:
        sa_event.listen(session.sync_session, "after_begin", _limit_statements)
        monitor = HealthMonitor(session, settings, schedules)
        return await monitor.check_system_health()
