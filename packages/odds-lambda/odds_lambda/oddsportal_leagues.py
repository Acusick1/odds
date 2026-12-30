"""The leagues collected from OddsPortal, and what is collected for each."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from odds_core.sports import SportKey
from odds_core.vocabulary import Market, Source

from odds_lambda.collection_calendar import CollectionSource, SportCollection
from odds_lambda.scheduling.decision import CadenceConfig

COLLECTOR = "oddsportal-collector"
"""The name the collector service records its heartbeat and failures under."""

# How often a game's odds are wanted, in hours, by how near its kick-off is.
ODDS_CADENCE = CadenceConfig(
    closing=1.5, pregame=2.0, day_before=4.0, early=4.0, opening=4.0, no_game=12.0, db_fallback=1.0
)
# How far ahead of kick-off a game's odds are wanted at that cadence.
GAME_HORIZON = timedelta(hours=48)


@dataclass(frozen=True, slots=True)
class LeagueSpec:
    """One league on OddsPortal.

    ``market`` is kept fresh for every game inside ``GAME_HORIZON``; ``decision_only`` markets
    are fetched only when a candidate reads them. ``settled_here`` leagues get their final
    scores from OddsPortal's results pages.
    """

    listing_path: str
    sport_key: SportKey
    sport_title: str
    market: Market = Market.ONE_X_TWO
    decision_only: tuple[Market, ...] = (Market.TOTALS,)
    settled_here: bool = True

    @property
    def markets(self) -> tuple[Market, ...]:
        return (self.market, *self.decision_only)

    @property
    def results_path(self) -> str:
        return f"{self.listing_path}results/"


LEAGUE_SPECS: tuple[LeagueSpec, ...] = (
    LeagueSpec("/football/england/premier-league/", "soccer_epl", "EPL"),
    LeagueSpec("/football/england/championship/", "soccer_efl_champ", "Championship"),
    LeagueSpec("/football/spain/laliga/", "soccer_spain_la_liga", "La Liga"),
    LeagueSpec("/football/italy/serie-a/", "soccer_italy_serie_a", "Serie A"),
    LeagueSpec("/football/germany/bundesliga/", "soccer_germany_bundesliga", "Bundesliga"),
    LeagueSpec("/football/france/ligue-1/", "soccer_france_ligue_one", "Ligue 1"),
    LeagueSpec(
        "/baseball/usa/mlb/",
        "baseball_mlb",
        "MLB",
        market=Market.H2H,
        decision_only=(),
        settled_here=False,
    ),
    LeagueSpec(
        "/basketball/usa/nba/",
        "basketball_nba",
        "NBA",
        market=Market.H2H,
        decision_only=(),
        settled_here=False,
    ),
)


def collection_source() -> CollectionSource:
    return CollectionSource(
        key="oddsportal",
        job_name=COLLECTOR,
        source=Source.ODDSPORTAL,
        cadence=ODDS_CADENCE,
        sports={
            spec.sport_key: SportCollection(GAME_HORIZON, (spec.market,)) for spec in LEAGUE_SPECS
        },
        skips_overnight=False,
        is_service=True,
    )


SOURCE = collection_source()
