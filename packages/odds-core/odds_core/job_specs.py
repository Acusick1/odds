from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING

from odds_core.sports import SportKey

if TYPE_CHECKING:
    from odds_core.config import Settings


@dataclass(frozen=True, slots=True)
class Cadence:
    closing: float
    pregame: float
    day_before: float
    early: float
    opening: float
    no_game: float
    db_fallback: float = 1.0


@dataclass(frozen=True, slots=True)
class Heartbeat:
    name: str
    hours: float
    sport: SportKey | None = None


@dataclass(frozen=True, slots=True)
class SportMap:
    module: str
    attribute: str


class JobFamily(StrEnum):
    """The shared resource a job's runs queue on, so the host's load is read per family."""

    ODDSPORTAL = "oddsportal"
    BETFAIR = "betfair"
    POLYMARKET = "polymarket"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class JobSpec:
    module: str
    function: str = "main"
    per_sport: bool = False
    sports: tuple[SportKey, ...] | SportMap | None = None
    bootstrap: bool = True
    bootstrap_function: str | None = None
    agent_bets: bool = False
    candidate_bets: bool = False
    paid_api: bool = False
    cron: str | None = None
    heartbeats: tuple[Heartbeat, ...] = ()
    cadence: Cadence | None = None
    sport_cadences: tuple[tuple[SportKey, Cadence], ...] = ()
    enabled: Callable[[Settings], bool] | None = None
    family: JobFamily = JobFamily.OTHER
    timeout: timedelta | None = None


JOB_SPECS: Mapping[str, JobSpec] = MappingProxyType(
    {
        "fetch-odds": JobSpec(
            module="odds_lambda.jobs.fetch_odds",
            per_sport=True,
            sports=("soccer_epl", "basketball_nba"),
            paid_api=True,
            heartbeats=(
                Heartbeat("fetch-odds-epl", 49, "soccer_epl"),
                Heartbeat("fetch-odds-nba", 35, "basketball_nba"),
            ),
            cadence=Cadence(
                closing=2.0, pregame=3.0, day_before=12.0, early=24.0, opening=48.0, no_game=24.0
            ),
            sport_cadences=(
                (
                    "basketball_nba",
                    Cadence(
                        closing=12.0,
                        pregame=12.0,
                        day_before=12.0,
                        early=24.0,
                        opening=24.0,
                        no_game=24.0,
                    ),
                ),
            ),
        ),
        "fetch-scores": JobSpec(
            module="odds_lambda.jobs.fetch_scores",
            per_sport=True,
            sports=("soccer_epl",),
            paid_api=True,
            heartbeats=(Heartbeat("fetch-scores-epl", 13, "soccer_epl"),),
        ),
        "update-status": JobSpec(module="odds_lambda.jobs.update_status"),
        "check-health": JobSpec(
            module="odds_lambda.jobs.check_health", heartbeats=(Heartbeat("check-health", 2, None),)
        ),
        "fetch-oddsportal": JobSpec(
            module="odds_lambda.jobs.fetch_oddsportal",
            family=JobFamily.ODDSPORTAL,
            per_sport=True,
            heartbeats=(
                Heartbeat("fetch-oddsportal-epl", 11, "soccer_epl"),
                Heartbeat("fetch-oddsportal-mlb", 12, "baseball_mlb"),
                Heartbeat("fetch-oddsportal-nba", 11, "basketball_nba"),
                Heartbeat("fetch-oddsportal-championship", 11, "soccer_efl_champ"),
                Heartbeat("fetch-oddsportal-laliga", 11, "soccer_spain_la_liga"),
                Heartbeat("fetch-oddsportal-seriea", 11, "soccer_italy_serie_a"),
                Heartbeat("fetch-oddsportal-bundesliga", 11, "soccer_germany_bundesliga"),
                Heartbeat("fetch-oddsportal-ligue1", 11, "soccer_france_ligue_one"),
            ),
            cadence=Cadence(
                closing=0.5,
                pregame=1.0,
                day_before=2.0,
                early=2.0,
                opening=2.0,
                no_game=6.0,
                db_fallback=1.0,
            ),
        ),
        "fetch-oddsportal-results": JobSpec(
            module="odds_lambda.jobs.fetch_oddsportal_results",
            family=JobFamily.ODDSPORTAL,
            per_sport=True,
            sports=(
                "soccer_epl",
                "soccer_efl_champ",
                "soccer_spain_la_liga",
                "soccer_italy_serie_a",
                "soccer_germany_bundesliga",
                "soccer_france_ligue_one",
            ),
            heartbeats=(
                Heartbeat("fetch-oddsportal-results-epl", 26, "soccer_epl"),
                Heartbeat("fetch-oddsportal-results-championship", 26, "soccer_efl_champ"),
                Heartbeat("fetch-oddsportal-results-laliga", 26, "soccer_spain_la_liga"),
                Heartbeat("fetch-oddsportal-results-seriea", 26, "soccer_italy_serie_a"),
                Heartbeat("fetch-oddsportal-results-bundesliga", 26, "soccer_germany_bundesliga"),
                Heartbeat("fetch-oddsportal-results-ligue1", 26, "soccer_france_ligue_one"),
            ),
        ),
        "fetch-mlb-results": JobSpec(
            module="odds_lambda.jobs.fetch_mlb_results",
            heartbeats=(Heartbeat("fetch-mlb-results", 26, None),),
        ),
        "agent-run": JobSpec(
            module="odds_lambda.jobs.agent_run",
            per_sport=True,
            bootstrap=False,
            bootstrap_function="schedule_next",
            agent_bets=True,
            cadence=Cadence(
                closing=1.0, pregame=4.0, day_before=4.0, early=12.0, opening=24.0, no_game=12.0
            ),
        ),
        "fetch-espn-games": JobSpec(
            module="odds_lambda.jobs.fetch_espn_games",
            per_sport=True,
            sports=(
                "soccer_epl",
                "basketball_nba",
                "soccer_efl_champ",
                "soccer_spain_la_liga",
                "soccer_italy_serie_a",
                "soccer_germany_bundesliga",
                "soccer_france_ligue_one",
            ),
            cron="0 6 * * *",
            heartbeats=(
                Heartbeat("fetch-espn-games", 26, "soccer_epl"),
                Heartbeat("fetch-espn-games-nba", 26, "basketball_nba"),
                Heartbeat("fetch-espn-games-championship", 26, "soccer_efl_champ"),
                Heartbeat("fetch-espn-games-laliga", 26, "soccer_spain_la_liga"),
                Heartbeat("fetch-espn-games-seriea", 26, "soccer_italy_serie_a"),
                Heartbeat("fetch-espn-games-bundesliga", 26, "soccer_germany_bundesliga"),
                Heartbeat("fetch-espn-games-ligue1", 26, "soccer_france_ligue_one"),
            ),
        ),
        "fetch-betfair-exchange": JobSpec(
            module="odds_lambda.jobs.fetch_betfair_exchange",
            family=JobFamily.BETFAIR,
            per_sport=True,
            sports=SportMap("odds_lambda.betfair.constants", "SPORT_CONFIG"),
            enabled=lambda settings: settings.betfair.enabled,
            heartbeats=(
                Heartbeat("fetch-betfair-exchange-epl", 10, "soccer_epl"),
                Heartbeat("fetch-betfair-exchange-mlb", 11, "baseball_mlb"),
                Heartbeat("fetch-betfair-exchange-nba", 11, "basketball_nba"),
                Heartbeat("fetch-betfair-exchange-championship", 10, "soccer_efl_champ"),
                Heartbeat("fetch-betfair-exchange-laliga", 10, "soccer_spain_la_liga"),
                Heartbeat("fetch-betfair-exchange-seriea", 10, "soccer_italy_serie_a"),
                Heartbeat("fetch-betfair-exchange-bundesliga", 10, "soccer_germany_bundesliga"),
                Heartbeat("fetch-betfair-exchange-ligue1", 10, "soccer_france_ligue_one"),
            ),
            cadence=Cadence(
                closing=0.25,
                pregame=0.5,
                day_before=2.0,
                early=2.0,
                opening=2.0,
                no_game=6.0,
                db_fallback=1.0,
            ),
        ),
        "fetch-polymarket-odds": JobSpec(
            module="odds_lambda.jobs.fetch_polymarket_odds",
            family=JobFamily.POLYMARKET,
            per_sport=True,
            sports=SportMap("odds_lambda.polymarket_sports", "POLYMARKET_SPORTS"),
            enabled=lambda settings: settings.polymarket.enabled,
            heartbeats=(
                Heartbeat("fetch-polymarket-odds-epl", 11, "soccer_epl"),
                Heartbeat("fetch-polymarket-odds-nba", 11, "basketball_nba"),
            ),
            cadence=Cadence(
                closing=1 / 12, pregame=0.25, day_before=0.25, early=0.5, opening=1, no_game=6
            ),
        ),
        "fetch-mlb-probables": JobSpec(
            module="odds_lambda.jobs.fetch_mlb_probables",
            per_sport=True,
            sports=("baseball_mlb",),
            cron="0 6 * * *",
            heartbeats=(Heartbeat("fetch-mlb-probables", 30, "baseball_mlb"),),
        ),
        "fetch-injuries": JobSpec(
            module="odds_lambda.jobs.fetch_injuries",
            per_sport=True,
            sports=("basketball_nba",),
            heartbeats=(Heartbeat("fetch-injuries-nba", 15, "basketball_nba"),),
            cadence=Cadence(
                closing=6.0,
                pregame=6.0,
                day_before=6.0,
                early=6.0,
                opening=6.0,
                no_game=6.0,
                db_fallback=1.0,
            ),
        ),
        "run-candidates": JobSpec(
            module="odds_lambda.jobs.run_candidates", per_sport=True, candidate_bets=True
        ),
        "backup-database": JobSpec(
            module="odds_lambda.jobs.backup_database",
            cron="0 5 * * *",
            heartbeats=(Heartbeat("backup-database", 26, None),),
            # A full pg_dump of the production database and its upload outgrew JOB_TIMEOUT.
            timeout=timedelta(hours=2),
        ),
    }
)


def job_cadence(job_name: str, sport: SportKey | None = None) -> Cadence:
    spec = JOB_SPECS[job_name]
    for key, cadence in spec.sport_cadences:
        if sport == key:
            return cadence
    if spec.cadence is None:
        raise ValueError(f"No forward cadence for {job_name}")
    return spec.cadence


def default_bootstrap_jobs() -> list[str]:
    return [name for name, spec in JOB_SPECS.items() if spec.bootstrap]


def default_heartbeat_expectations() -> dict[str, float]:
    return {beat.name: beat.hours for spec in JOB_SPECS.values() for beat in spec.heartbeats}


def heartbeat_name(job_name: str, sport: SportKey | None = None) -> str:
    for beat in JOB_SPECS[job_name].heartbeats:
        if beat.sport == sport:
            return beat.name
    raise ValueError(f"No heartbeat for {job_name}, {sport}")
