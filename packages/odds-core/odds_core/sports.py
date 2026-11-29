"""Supported sport keys for the odds pipeline.

Values match The Odds API's sport key convention and are used as the
``sport_key`` on ``Event`` rows and as the ``sport`` argument across
scheduler jobs, MCP tools, and CLI commands.
"""

from datetime import date, datetime, time, timedelta
from typing import Literal, get_args
from zoneinfo import ZoneInfo

SportKey = Literal[
    "soccer_epl",
    "soccer_efl_champ",
    "soccer_spain_la_liga",
    "soccer_italy_serie_a",
    "soccer_germany_bundesliga",
    "soccer_france_ligue_one",
    "soccer_england_league1",
    "soccer_england_league2",
    "soccer_spl",
    "soccer_germany_bundesliga2",
    "soccer_italy_serie_b",
    "soccer_spain_segunda_division",
    "soccer_france_ligue_two",
    "soccer_netherlands_eredivisie",
    "soccer_belgium_first_div",
    "soccer_portugal_primeira_liga",
    "soccer_turkey_super_league",
    "soccer_greece_super_league",
    "baseball_mlb",
    "basketball_nba",
]

SUPPORTED_SPORTS: tuple[SportKey, ...] = get_args(SportKey)

LEAGUE_TIMEZONES: dict[SportKey, ZoneInfo] = {
    "soccer_epl": ZoneInfo("Europe/London"),
    "soccer_efl_champ": ZoneInfo("Europe/London"),
    "soccer_spain_la_liga": ZoneInfo("Europe/Madrid"),
    "soccer_italy_serie_a": ZoneInfo("Europe/Rome"),
    "soccer_germany_bundesliga": ZoneInfo("Europe/Berlin"),
    "soccer_france_ligue_one": ZoneInfo("Europe/Paris"),
    "soccer_england_league1": ZoneInfo("Europe/London"),
    "soccer_england_league2": ZoneInfo("Europe/London"),
    "soccer_spl": ZoneInfo("Europe/London"),
    "soccer_germany_bundesliga2": ZoneInfo("Europe/Berlin"),
    "soccer_italy_serie_b": ZoneInfo("Europe/Rome"),
    "soccer_spain_segunda_division": ZoneInfo("Europe/Madrid"),
    "soccer_france_ligue_two": ZoneInfo("Europe/Paris"),
    "soccer_netherlands_eredivisie": ZoneInfo("Europe/Amsterdam"),
    "soccer_belgium_first_div": ZoneInfo("Europe/Brussels"),
    "soccer_portugal_primeira_liga": ZoneInfo("Europe/Lisbon"),
    "soccer_turkey_super_league": ZoneInfo("Europe/Istanbul"),
    "soccer_greece_super_league": ZoneInfo("Europe/Athens"),
    "baseball_mlb": ZoneInfo("America/New_York"),
    "basketball_nba": ZoneInfo("America/New_York"),
}


def game_day_window(sport: SportKey, day: date) -> tuple[datetime, datetime]:
    """The half-open span of ``day`` on the league's local calendar."""
    tz = LEAGUE_TIMEZONES[sport]
    return (
        datetime.combine(day, time(), tzinfo=tz),
        datetime.combine(day + timedelta(days=1), time(), tzinfo=tz),
    )
