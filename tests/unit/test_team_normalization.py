"""Tests for team name normalization and Event field validator."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from odds_core.api_models import parse_api_event
from odds_core.league_teams import LEAGUE_TEAMS, UnknownTeam, league_team
from odds_core.models import Event, EventStatus
from odds_core.team import LEAGUE_TEAM_ALIASES, league_team_name, normalize_team_name
from odds_core.utils import relabel_three_way_markets
from odds_core.vocabulary import Source
from odds_lambda.live_events import DroppedGame, LiveEventFinder, SkipReason
from odds_lambda.mlb_game_resolver import GameRow, ResolutionRule, ResolvedGame
from odds_lambda.price_rows import expand_envelope
from odds_lambda.storage.event_resolver import Resolution, ResolvedEvent, StaleListing
from sqlalchemy.ext.asyncio import AsyncSession


class TestNormalizeTeamName:
    """Unit tests for normalize_team_name()."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # OddsPortal aliases
            ("Wolverhampton Wanderers", "Wolves"),
            ("Tottenham Hotspur", "Tottenham"),
            ("Manchester United", "Manchester Utd"),
            ("Newcastle United", "Newcastle"),
            ("Nottingham Forest", "Nottingham"),
            ("Sheffield United", "Sheffield Utd"),
            ("West Ham United", "West Ham"),
            ("Brighton and Hove Albion", "Brighton"),
            ("Leeds United", "Leeds"),
            # Passthrough for canonical names
            ("Arsenal", "Arsenal"),
            ("Wolves", "Wolves"),
            ("Tottenham", "Tottenham"),
            ("Manchester Utd", "Manchester Utd"),
            ("Brighton", "Brighton"),
            ("Chelsea", "Chelsea"),
            ("Liverpool", "Liverpool"),
            # Whitespace cleanup
            ("  manchester   united ", "Manchester Utd"),
            ("\tArsenal\n", "Arsenal"),
            ("  Wolverhampton   Wanderers  ", "Wolves"),
            # Case insensitivity
            ("wolverhampton wanderers", "Wolves"),
            ("TOTTENHAM HOTSPUR", "Tottenham"),
            ("manchester united", "Manchester Utd"),
            # Other source variants
            ("Brighton & Hove Albion", "Brighton"),
            ("AFC Bournemouth", "Bournemouth"),
            ("Leicester City", "Leicester"),
            ("Cardiff City", "Cardiff"),
            ("Nott'm Forest", "Nottingham"),
            ("West Bromwich Albion", "West Brom"),
            ("Spurs", "Tottenham"),
            ("Coventry City", "Coventry"),
            ("Coventry", "Coventry"),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        assert normalize_team_name(raw) == expected

    def test_unknown_team_passthrough(self) -> None:
        assert normalize_team_name("Some Random FC") == "Some Random FC"


# Spellings in stored La Liga events that FOOTBALL_CLUBS below does not cover, by canonical name.
LA_LIGA_STORED_SPELLINGS: dict[str, list[str]] = {
    "Athletic Bilbao": ["Ath. Bilbao"],
    "Atlético Madrid": ["Atletico Madrid"],
    "Celta Vigo": ["Celta de Vigo"],
    "Deportivo La Coruña": ["A Coruna", "Dep. A Coruna", "La Coruna"],
    "Racing Santander": ["Santander"],
    "Real Betis": ["Bétis"],
}


class TestLaLigaStoredSpellings:
    @pytest.mark.parametrize("canonical", list(LA_LIGA_STORED_SPELLINGS))
    def test_every_spelling_maps_to_the_canonical_name(self, canonical: str) -> None:
        spellings = [canonical, *LA_LIGA_STORED_SPELLINGS[canonical]]
        assert {normalize_team_name(s) for s in spellings} == {canonical}


# Each club's spellings in its 2024-26 seasons: football-data.co.uk, OddsPortal results, and the
# Odds API's free /events listing on 2026-11-05 (None for a club it no longer lists).
FOOTBALL_CLUBS: dict[str, list[tuple[str, str, str | None]]] = {
    "soccer_efl_champ": [
        ("Birmingham", "Birmingham", "Birmingham City"),
        ("Blackburn", "Blackburn", "Blackburn Rovers"),
        ("Bristol City", "Bristol City", "Bristol City"),
        ("Burnley", "Burnley", "Burnley"),
        ("Cardiff", "Cardiff", "Cardiff City"),
        ("Charlton", "Charlton", "Charlton Athletic"),
        ("Coventry", "Coventry", "Coventry City"),
        ("Derby", "Derby", "Derby County"),
        ("Hull", "Hull", "Hull City"),
        ("Ipswich", "Ipswich", "Ipswich Town"),
        ("Leeds", "Leeds", "Leeds United"),
        ("Leicester", "Leicester", None),
        ("Luton", "Luton", None),
        ("Middlesbrough", "Middlesbrough", "Middlesbrough"),
        ("Millwall", "Millwall", "Millwall"),
        ("Norwich", "Norwich", "Norwich City"),
        ("Oxford", "Oxford Utd", None),
        ("Plymouth", "Plymouth", None),
        ("Portsmouth", "Portsmouth", "Portsmouth"),
        ("Preston", "Preston", "Preston North End"),
        ("QPR", "QPR", "Queens Park Rangers"),
        ("Sheffield United", "Sheffield Utd", "Sheffield United"),
        ("Sheffield Weds", "Sheffield Wed", None),
        ("Southampton", "Southampton", "Southampton"),
        ("Stoke", "Stoke", "Stoke City"),
        ("Sunderland", "Sunderland", "Sunderland"),
        ("Swansea", "Swansea", "Swansea City"),
        ("Watford", "Watford", "Watford"),
        ("West Brom", "West Brom", "West Bromwich Albion"),
        ("Wrexham", "Wrexham", "Wrexham AFC"),
    ],
    "soccer_spain_la_liga": [
        ("Alaves", "Alaves", "Alavés"),
        ("Ath Bilbao", "Ath Bilbao", "Athletic Bilbao"),
        ("Ath Madrid", "Atl. Madrid", "Atlético Madrid"),
        ("Barcelona", "Barcelona", "Barcelona"),
        ("Betis", "Betis", "Real Betis"),
        ("Celta", "Celta Vigo", "Celta Vigo"),
        ("Elche", "Elche", "Elche CF"),
        ("Espanol", "Espanyol", "Espanyol"),
        ("Getafe", "Getafe", "Getafe"),
        ("Girona", "Girona", "Girona FC"),
        ("Las Palmas", "Las Palmas", "Las Palmas"),
        ("Leganes", "Leganes", "Leganés"),
        ("Levante", "Levante", "Levante"),
        ("Mallorca", "Mallorca", "Mallorca"),
        ("Osasuna", "Osasuna", "CA Osasuna"),
        ("Oviedo", "Oviedo", "Oviedo"),
        ("Real Madrid", "Real Madrid", "Real Madrid"),
        ("Sevilla", "Sevilla", "Sevilla"),
        ("Sociedad", "Real Sociedad", "Real Sociedad"),
        ("Valencia", "Valencia", "Valencia"),
        ("Valladolid", "Valladolid", "Real Valladolid CF"),
        ("Vallecano", "Rayo Vallecano", "Rayo Vallecano"),
        ("Villarreal", "Villarreal", "Villarreal"),
    ],
    "soccer_italy_serie_a": [
        ("Atalanta", "Atalanta", "Atalanta BC"),
        ("Bologna", "Bologna", "Bologna"),
        ("Cagliari", "Cagliari", "Cagliari"),
        ("Como", "Como", "Como"),
        ("Cremonese", "Cremonese", "Cremonese"),
        ("Empoli", "Empoli", "Empoli"),
        ("Fiorentina", "Fiorentina", "Fiorentina"),
        ("Genoa", "Genoa", "Genoa"),
        ("Inter", "Inter", "Inter Milan"),
        ("Juventus", "Juventus", "Juventus"),
        ("Lazio", "Lazio", "Lazio"),
        ("Lecce", "Lecce", "Lecce"),
        ("Milan", "AC Milan", "AC Milan"),
        ("Monza", "Monza", "Monza"),
        ("Napoli", "Napoli", "Napoli"),
        ("Parma", "Parma", "Parma"),
        ("Pisa", "Pisa", "Pisa"),
        ("Roma", "AS Roma", "AS Roma"),
        ("Sassuolo", "Sassuolo", "Sassuolo"),
        ("Torino", "Torino", "Torino"),
        ("Udinese", "Udinese", "Udinese"),
        ("Venezia", "Venezia", "Venezia"),
        ("Verona", "Verona", "Hellas Verona"),
    ],
    "soccer_germany_bundesliga": [
        ("Augsburg", "Augsburg", "Augsburg"),
        ("Bayern Munich", "Bayern Munich", "Bayern Munich"),
        ("Bochum", "Bochum", "VfL Bochum"),
        ("Dortmund", "Dortmund", "Borussia Dortmund"),
        ("Ein Frankfurt", "Eintracht Frankfurt", "Eintracht Frankfurt"),
        ("FC Koln", "FC Koln", "1. FC Köln"),
        ("Freiburg", "Freiburg", "SC Freiburg"),
        ("Hamburg", "Hamburger SV", "Hamburger SV"),
        ("Heidenheim", "Heidenheim", "1. FC Heidenheim"),
        ("Hoffenheim", "Hoffenheim", "TSG Hoffenheim"),
        ("Holstein Kiel", "Holstein Kiel", "Holstein Kiel"),
        ("Leverkusen", "Bayer Leverkusen", "Bayer Leverkusen"),
        ("M'gladbach", "B. Monchengladbach", "Borussia Monchengladbach"),
        ("Mainz", "Mainz", "FSV Mainz 05"),
        ("RB Leipzig", "RB Leipzig", "RB Leipzig"),
        ("St Pauli", "St. Pauli", "FC St. Pauli"),
        ("Stuttgart", "Stuttgart", "VfB Stuttgart"),
        ("Union Berlin", "Union Berlin", "Union Berlin"),
        ("Werder Bremen", "Werder Bremen", "Werder Bremen"),
        ("Wolfsburg", "Wolfsburg", "VfL Wolfsburg"),
    ],
    "soccer_france_ligue_one": [
        ("Angers", "Angers", "Angers"),
        ("Auxerre", "Auxerre", "Auxerre"),
        ("Brest", "Brest", "Brest"),
        ("Le Havre", "Le Havre", "Le Havre"),
        ("Lens", "Lens", "RC Lens"),
        ("Lille", "Lille", "Lille"),
        ("Lorient", "Lorient", "Lorient"),
        ("Lyon", "Lyon", "Lyon"),
        ("Marseille", "Marseille", "Marseille"),
        ("Metz", "Metz", "Metz"),
        ("Monaco", "Monaco", "AS Monaco"),
        ("Montpellier", "Montpellier", "Montpellier"),
        ("Nantes", "Nantes", "Nantes"),
        ("Nice", "Nice", "Nice"),
        ("Paris FC", "Paris FC", "Paris FC"),
        ("Paris SG", "PSG", "Paris Saint Germain"),
        ("Reims", "Reims", "Stade de Reims"),
        ("Rennes", "Rennes", "Rennes"),
        ("St Etienne", "St Etienne", "Saint Etienne"),
        ("Strasbourg", "Strasbourg", "Strasbourg"),
        ("Toulouse", "Toulouse", "Toulouse"),
    ],
}


class TestFootballLeagueAliases:
    @pytest.mark.parametrize("sport", list(FOOTBALL_CLUBS))
    def test_each_club_has_one_name_across_sources(self, sport: str) -> None:
        for spellings in FOOTBALL_CLUBS[sport]:
            names = {normalize_team_name(s) for s in spellings if s is not None}
            assert len(names) == 1, spellings

    @pytest.mark.parametrize("sport", list(FOOTBALL_CLUBS))
    def test_no_two_clubs_share_a_name(self, sport: str) -> None:
        clubs = FOOTBALL_CLUBS[sport]
        assert len({normalize_team_name(fduk) for fduk, _, _ in clubs}) == len(clubs)


# The Odds API's spellings of clubs promoted since 2024-26, from its 2026-27 historical
# responses on 2026-11-26, by league.
PROMOTED_ODDS_API_SPELLINGS: dict[str, dict[str, str]] = {
    "soccer_efl_champ": {
        "Bolton Wanderers": "Bolton",
        "Lincoln City": "Lincoln",
        "West Ham United": "West Ham",
        "Wolverhampton Wanderers": "Wolves",
    },
    "soccer_france_ligue_one": {"Le Mans FC": "Le Mans", "Troyes": "Troyes"},
    "soccer_germany_bundesliga": {
        "Elversberg": "Elversberg",
        "FC Schalke 04": "Schalke",
        "SC Paderborn": "Paderborn",
    },
    "soccer_italy_serie_a": {"Frosinone": "Frosinone"},
    "soccer_spain_la_liga": {
        "Deportivo La Coruña": "Deportivo La Coruña",
        "Málaga": "Málaga",
        "Real Racing Club de Santander": "Racing Santander",
    },
}


class TestPromotedClubOddsApiSpellings:
    @pytest.mark.parametrize("sport", list(PROMOTED_ODDS_API_SPELLINGS))
    def test_each_spelling_maps_to_a_league_team(self, sport: str) -> None:
        for spelling, canonical in PROMOTED_ODDS_API_SPELLINGS[sport].items():
            assert normalize_team_name(spelling) == canonical
            assert canonical in LEAGUE_TEAMS[sport]


# The Odds API's and football-data.co.uk's spellings of the clubs of the 2022-23 season from
# April 2023 and the 2023-24 season that the lists lacked, from the Odds API's historical
# events responses on 2026-11-28 for 2023-03-25 to 2024-06-01, by league.
SEASONS_2022_24_SPELLINGS: dict[str, dict[str, str]] = {
    "soccer_efl_champ": {
        "Blackpool": "Blackpool",
        "Huddersfield Town": "Huddersfield",
        "Luton Town": "Luton",
        "Reading": "Reading",
        "Rotherham United": "Rotherham United",
        "West Bromwich": "West Brom",
        "Wigan Athletic": "Wigan Athletic",
        "Huddersfield": "Huddersfield",
        "Rotherham": "Rotherham United",
        "Wigan": "Wigan Athletic",
    },
    "soccer_france_ligue_one": {
        "AC Ajaccio": "AC Ajaccio",
        "Clermont": "Clermont",
        "Ajaccio": "AC Ajaccio",
    },
    "soccer_germany_bundesliga": {
        "FC Heidenheim": "1. FC Heidenheim",
        "Hertha Berlin": "Hertha Berlin",
        "SV Darmstadt 98": "SV Darmstadt 98",
        "Darmstadt": "SV Darmstadt 98",
        "Hertha": "Hertha Berlin",
    },
    "soccer_italy_serie_a": {
        "Hellas Verona FC": "Hellas Verona",
        "Salernitana": "Salernitana",
        "Sampdoria": "Sampdoria",
        "Spezia": "Spezia",
    },
    "soccer_spain_la_liga": {
        "Almería": "Almería",
        "Cádiz CF": "Cádiz CF",
        "Granada CF": "Granada CF",
        "Almeria": "Almería",
        "Cadiz": "Cádiz CF",
        "Granada": "Granada CF",
    },
}


class TestSeasons2022To24Spellings:
    @pytest.mark.parametrize("sport", list(SEASONS_2022_24_SPELLINGS))
    def test_each_spelling_maps_to_a_league_team(self, sport: str) -> None:
        for spelling, canonical in SEASONS_2022_24_SPELLINGS[sport].items():
            assert normalize_team_name(spelling) == canonical
            assert canonical in LEAGUE_TEAMS[sport]


class TestEventFieldValidator:
    """Test that Event model normalizes team names on construction."""

    def test_normalizes_home_team(self) -> None:
        event = Event(
            id=1,
            sport_key="soccer_epl",
            sport_title="EPL",
            commence_time=datetime(2026, 1, 1, tzinfo=UTC),
            home_team="Wolverhampton Wanderers",
            away_team="Arsenal",
        )
        assert event.home_team == "Wolves"

    def test_normalizes_away_team(self) -> None:
        event = Event(
            id=2,
            sport_key="soccer_epl",
            sport_title="EPL",
            commence_time=datetime(2026, 1, 1, tzinfo=UTC),
            home_team="Arsenal",
            away_team="Tottenham Hotspur",
        )
        assert event.away_team == "Tottenham"

    def test_normalizes_both_teams(self) -> None:
        event = Event(
            id=3,
            sport_key="soccer_epl",
            sport_title="EPL",
            commence_time=datetime(2026, 1, 1, tzinfo=UTC),
            home_team="Manchester United",
            away_team="Newcastle United",
        )
        assert event.home_team == "Manchester Utd"
        assert event.away_team == "Newcastle"

    def test_canonical_names_unchanged(self) -> None:
        event = Event(
            id=4,
            sport_key="soccer_epl",
            sport_title="EPL",
            commence_time=datetime(2026, 1, 1, tzinfo=UTC),
            home_team="Arsenal",
            away_team="Chelsea",
        )
        assert event.home_team == "Arsenal"
        assert event.away_team == "Chelsea"

    def test_whitespace_cleaned(self) -> None:
        event = Event(
            id=5,
            sport_key="soccer_epl",
            sport_title="EPL",
            commence_time=datetime(2026, 1, 1, tzinfo=UTC),
            home_team="  Manchester   City ",
            away_team="Liverpool",
        )
        assert event.home_team == "Manchester City"


async def _resolve(
    session: AsyncSession,
    home_team: str,
    away_team: str,
    start: datetime,
    sport_key: str = "soccer_epl",
    game_pk: int | None = None,
) -> tuple[str, bool]:
    game = GameRow(home_team, away_team, start)
    resolutions = (
        {} if game_pk is None else {game: ResolvedGame(game_pk, ResolutionRule.SINGLE_GAME)}
    )
    finder = LiveEventFinder(sport_key, sport_key, resolutions)
    found = await finder.resolve(session, game, Source.ODDSPORTAL, None)
    assert isinstance(found, ResolvedEvent)
    await session.flush()
    return found.event.id, found.resolution is Resolution.CREATED


class TestLiveEventFinderNormalization:
    @pytest.mark.asyncio
    async def test_finds_existing_event_with_alias_input(self, test_session) -> None:
        test_session.add(
            Event(
                id=1,
                sport_key="soccer_epl",
                sport_title="EPL",
                commence_time=datetime(2026, 4, 15, 15, 0, tzinfo=UTC),
                home_team="Wolves",
                away_team="Arsenal",
                status=EventStatus.SCHEDULED,
            )
        )
        await test_session.flush()

        event_id, created = await _resolve(
            test_session,
            "Wolverhampton Wanderers",
            "Arsenal",
            datetime(2026, 4, 15, 16, 0, tzinfo=UTC),
        )

        assert (event_id, created) == (1, False)


class TestLiveEventFinderCreates:
    @pytest.mark.asyncio
    async def test_creates_an_event_when_none_exists(self, test_session) -> None:
        event_id, created = await _resolve(
            test_session, "Arsenal", "Chelsea", datetime.now(UTC) + timedelta(days=7)
        )

        assert created is True
        assert isinstance(event_id, int)

    @pytest.mark.asyncio
    async def test_re_listing_is_idempotent(self, test_session) -> None:
        start = datetime.now(UTC) + timedelta(days=7)

        first = await _resolve(test_session, "Arsenal", "Chelsea", start)
        second = await _resolve(test_session, "Arsenal", "Chelsea", start + timedelta(minutes=35))

        assert first == (first[0], True)
        assert second == (first[0], False)


class TestLiveEventFinderMatchWindow:
    """MLB games stored as one event each: back-to-back series games and doubleheaders."""

    @pytest.mark.asyncio
    async def test_same_teams_consecutive_days_are_distinct_events(self, test_session) -> None:
        day_one = (datetime.now(UTC) + timedelta(days=1)).replace(
            hour=23, minute=10, second=0, microsecond=0
        )

        first = await _resolve(
            test_session, "New York Yankees", "Boston Red Sox", day_one, "baseball_mlb", 1001
        )
        second = await _resolve(
            test_session,
            "New York Yankees",
            "Boston Red Sox",
            day_one + timedelta(days=1),
            "baseball_mlb",
            1002,
        )

        assert first[1] and second[1]
        assert first[0] != second[0]

    @pytest.mark.asyncio
    async def test_same_day_doubleheader_games_are_distinct_events(self, test_session) -> None:
        game_one = (datetime.now(UTC) + timedelta(days=1)).replace(
            hour=13, minute=0, second=0, microsecond=0
        )

        first = await _resolve(
            test_session, "Chicago Cubs", "St. Louis Cardinals", game_one, "baseball_mlb", 1001
        )
        second = await _resolve(
            test_session,
            "Chicago Cubs",
            "St. Louis Cardinals",
            game_one + timedelta(hours=5),
            "baseball_mlb",
            1002,
        )

        assert first[1] and second[1]
        assert first[0] != second[0]


class TestLiveEventFinderStaleListing:
    """A live listing never creates an event whose start is over an hour past."""

    @pytest.mark.asyncio
    async def test_accepts_a_listing_within_the_window(self, test_session) -> None:
        event_id, created = await _resolve(
            test_session, "Arsenal", "Chelsea", datetime.now(UTC) - timedelta(minutes=30)
        )

        assert created is True

    @pytest.mark.asyncio
    async def test_refuses_to_create_a_stale_event(self, test_session) -> None:
        with pytest.raises(StaleListing, match="too far past"):
            await _resolve(
                test_session, "Arsenal", "Chelsea", datetime.now(UTC) - timedelta(hours=2)
            )

    @pytest.mark.asyncio
    async def test_finds_an_existing_stale_event_without_creating(self, test_session) -> None:
        match_date = datetime.now(UTC) - timedelta(hours=5)
        test_session.add(
            Event(
                id=1,
                sport_key="soccer_epl",
                sport_title="EPL",
                commence_time=match_date,
                home_team="Arsenal",
                away_team="Chelsea",
                status=EventStatus.SCHEDULED,
            )
        )
        await test_session.flush()

        event_id, created = await _resolve(test_session, "Arsenal", "Chelsea", match_date)

        assert (event_id, created) == (1, False)


# The Odds API's spellings of the clubs of the backfill-only football leagues, from its
# historical events responses for 2023-03 to 2026-11, by league.
BACKFILL_LEAGUE_ODDS_API_SPELLINGS: dict[str, dict[str, str]] = {
    "soccer_england_league1": {
        "Accrington Stanley": "Accrington Stanley",
        "Barnsley": "Barnsley",
        "Birmingham City": "Birmingham City",
        "Blackpool": "Blackpool",
        "Bolton": "Bolton",
        "Bolton Wanderers": "Bolton",
        "Bradford City": "Bradford City",
        "Bristol Rovers": "Bristol Rovers",
        "Bromley FC": "Bromley FC",
        "Burton Albion": "Burton Albion",
        "Cambridge United": "Cambridge United",
        "Cardiff City": "Cardiff",
        "Carlisle United": "Carlisle United",
        "Charlton Athletic": "Charlton Athletic",
        "Cheltenham": "Cheltenham Town",
        "Crawley Town": "Crawley Town",
        "Derby County": "Derby County",
        "Doncaster Rovers": "Doncaster Rovers",
        "Exeter City": "Exeter City",
        "Fleetwood Town": "Fleetwood Town",
        "Forest Green Rovers": "Forest Green Rovers",
        "Huddersfield Town": "Huddersfield",
        "Ipswich Town": "Ipswich",
        "Leicester City": "Leicester",
        "Leyton Orient": "Leyton Orient",
        "Lincoln City": "Lincoln",
        "Luton": "Luton",
        "Mansfield Town": "Mansfield Town",
        "Milton Keynes Dons": "Milton Keynes Dons",
        "Morecambe": "Morecambe",
        "Northampton Town": "Northampton Town",
        "Notts County": "Notts County",
        "Oxford United": "Oxford United",
        "Peterborough United": "Peterborough United",
        "Plymouth Argyle": "Plymouth Argyle",
        "Port Vale": "Port Vale",
        "Portsmouth": "Portsmouth",
        "Reading": "Reading",
        "Rotherham United": "Rotherham United",
        "Sheffield Wednesday": "Sheffield Wednesday",
        "Shrewsbury Town": "Shrewsbury Town",
        "Stevenage": "Stevenage",
        "Stockport County FC": "Stockport County FC",
        "Wigan Athletic": "Wigan Athletic",
        "Wimbledon": "AFC Wimbledon",
        "Wrexham AFC": "Wrexham AFC",
        "Wycombe Wanderers": "Wycombe Wanderers",
    },
    "soccer_england_league2": {
        "AFC Wimbledon": "AFC Wimbledon",
        "Accrington Stanley": "Accrington Stanley",
        "Barnet": "Barnet",
        "Barrow": "Barrow",
        "Bradford City": "Bradford City",
        "Bristol Rovers": "Bristol Rovers",
        "Bromley FC": "Bromley FC",
        "Cambridge United": "Cambridge United",
        "Carlisle United": "Carlisle United",
        "Cheltenham Town": "Cheltenham Town",
        "Chesterfield FC": "Chesterfield FC",
        "Colchester United": "Colchester United",
        "Crawley Town": "Crawley Town",
        "Crewe Alexandra": "Crewe Alexandra",
        "Doncaster Rovers": "Doncaster Rovers",
        "Exeter City": "Exeter City",
        "Fleetwood Town": "Fleetwood Town",
        "Forest Green Rovers": "Forest Green Rovers",
        "Gillingham": "Gillingham",
        "Grimsby Town": "Grimsby Town",
        "Harrogate Town": "Harrogate Town",
        "Hartlepool United": "Hartlepool United",
        "Leyton Orient": "Leyton Orient",
        "Mansfield Town": "Mansfield Town",
        "Milton Keynes Dons": "Milton Keynes Dons",
        "Morecambe": "Morecambe",
        "Newport County": "Newport County",
        "Northampton Town": "Northampton Town",
        "Notts County": "Notts County",
        "Oldham Athletic": "Oldham Athletic",
        "Port Vale": "Port Vale",
        "Rochdale": "Rochdale",
        "Rotherham United": "Rotherham United",
        "Salford City": "Salford City",
        "Shrewsbury Town": "Shrewsbury Town",
        "Stevenage": "Stevenage",
        "Stockport County FC": "Stockport County FC",
        "Sutton United": "Sutton United",
        "Swindon Town": "Swindon Town",
        "Tranmere Rovers": "Tranmere Rovers",
        "Walsall": "Walsall",
        "Wimbledon": "AFC Wimbledon",
        "Wrexham AFC": "Wrexham AFC",
        "York City": "York City",
    },
    "soccer_spl": {
        "Aberdeen": "Aberdeen",
        "Celtic": "Celtic",
        "Dundee FC": "Dundee FC",
        "Dundee United": "Dundee United",
        "Falkirk F.C.": "Falkirk F.C.",
        "Hearts": "Hearts",
        "Hibernian": "Hibernian",
        "Kilmarnock": "Kilmarnock",
        "Livingston": "Livingston",
        "Motherwell": "Motherwell",
        "Partick Thistle": "Partick Thistle",
        "Raith Rovers": "Raith Rovers",
        "Rangers": "Rangers",
        "Ross County": "Ross County",
        "St Johnstone": "St Johnstone",
        "St Mirren": "St Mirren",
    },
    "soccer_germany_bundesliga2": {
        "1. FC Heidenheim": "1. FC Heidenheim",
        "1. FC Kaiserslautern": "1. FC Kaiserslautern",
        "1. FC Köln": "1. FC Köln",
        "1. FC Magdeburg": "1. FC Magdeburg",
        "1. FC Nürnberg": "1. FC Nürnberg",
        "1. FC Saarbrücken": "1. FC Saarbrücken",
        "Arminia Bielefeld": "Arminia Bielefeld",
        "Darmstadt 98": "SV Darmstadt 98",
        "Dynamo Dresden": "Dynamo Dresden",
        "Eintracht Braunschweig": "Eintracht Braunschweig",
        "Elversberg": "Elversberg",
        "FC Energie Cottbus": "FC Energie Cottbus",
        "FC Schalke 04": "Schalke",
        "FC St. Pauli": "FC St. Pauli",
        "Fortuna Düsseldorf": "Fortuna Düsseldorf",
        "Greuther Fürth": "Greuther Fürth",
        "Hamburger SV": "Hamburger SV",
        "Hannover 96": "Hannover 96",
        "Hansa Rostock": "Hansa Rostock",
        "Hertha Berlin": "Hertha Berlin",
        "Holstein Kiel": "Holstein Kiel",
        "Jahn Regensburg": "Jahn Regensburg",
        "Karlsruher SC": "Karlsruher SC",
        "Rot-Weiss Essen": "Rot-Weiss Essen",
        "SC Paderborn": "Paderborn",
        "SC Preußen Münster": "SC Preußen Münster",
        "SSV Ulm 1846": "SSV Ulm 1846",
        "SV Darmstadt 98": "SV Darmstadt 98",
        "SV Sandhausen": "SV Sandhausen",
        "VfL Bochum": "VfL Bochum",
        "VfL Osnabrück": "VfL Osnabrück",
        "VfL Wolfsburg": "VfL Wolfsburg",
        "Wehen Wiesbaden": "Wehen Wiesbaden",
    },
    "soccer_italy_serie_b": {
        "Arezzo": "Arezzo",
        "Ascoli": "Ascoli",
        "Avellino": "Avellino",
        "Bari": "Bari",
        "Benevento": "Benevento",
        "Brescia": "Brescia",
        "Cagliari": "Cagliari",
        "Carrarese": "Carrarese",
        "Cesena FC": "Cesena FC",
        "Cittadella": "Cittadella",
        "Como": "Como",
        "Cosenza": "Cosenza",
        "Cremonese": "Cremonese",
        "Empoli": "Empoli",
        "Feralpisalò": "Feralpisalò",
        "Frosinone": "Frosinone",
        "Genoa": "Genoa",
        "Hellas Verona": "Hellas Verona",
        "Juve Stabia": "Juve Stabia",
        "Lecce": "Lecce",
        "Lecco": "Lecco",
        "Mantova": "Mantova",
        "Modena": "Modena",
        "Monza": "Monza",
        "Padova": "Padova",
        "Palermo": "Palermo",
        "Parma": "Parma",
        "Perugia": "Perugia",
        "Pescara": "Pescara",
        "Pisa": "Pisa",
        "Reggiana": "Reggiana",
        "Reggina": "Reggina",
        "SPAL": "SPAL",
        "Salernitana": "Salernitana",
        "Sampdoria": "Sampdoria",
        "Sassuolo": "Sassuolo",
        "Spezia": "Spezia",
        "Südtirol": "Südtirol",
        "Ternana": "Ternana",
        "US Catanzaro 1929": "US Catanzaro 1929",
        "Venezia": "Venezia",
        "Vicenza": "Vicenza",
        "Virtus Entella": "Virtus Entella",
    },
    "soccer_spain_segunda_division": {
        "AD Ceuta FC": "AD Ceuta FC",
        "Alavés": "Alavés",
        "Albacete": "Albacete",
        "Alcorcón": "Alcorcón",
        "Almería": "Almería",
        "Andorra CF": "Andorra CF",
        "Burgos CF": "Burgos CF",
        "CD Castellón": "CD Castellón",
        "CD Eldense": "CD Eldense",
        "CD Mirandés": "CD Mirandés",
        "Celta Fortuna": "Celta Fortuna",
        "Cultural Leonesa": "Cultural Leonesa",
        "Cádiz CF": "Cádiz CF",
        "Córdoba": "Córdoba",
        "Deportivo La Coruña": "Deportivo La Coruña",
        "Elche": "Elche CF",
        "FC Cartagena": "FC Cartagena",
        "Girona FC": "Girona",
        "Granada CF": "Granada CF",
        "Las Palmas": "Las Palmas",
        "Leganés": "Leganés",
        "Levante": "Levante",
        "Lugo": "Lugo",
        "Mallorca": "Mallorca",
        "Málaga": "Málaga",
        "Oviedo": "Oviedo",
        "RCD Espanyol": "Espanyol",
        "Racing de Ferrol": "Racing de Ferrol",
        "Real Racing Club de Santander": "Racing Santander",
        "Real Sociedad B": "Real Sociedad B",
        "Real Valladolid CF": "Real Valladolid",
        "SD Amorebieta": "SD Amorebieta",
        "SD Eibar": "SD Eibar",
        "SD Huesca": "SD Huesca",
        "SD Ponferradina": "SD Ponferradina",
        "Sabadell FC": "Sabadell FC",
        "Sporting Gijón": "Sporting Gijón",
        "Tenerife": "Tenerife",
        "UD Ibiza": "UD Ibiza",
        "Villarreal": "Villarreal",
        "Zaragoza": "Zaragoza",
    },
    "soccer_france_ligue_two": {
        "AC Ajaccio": "AC Ajaccio",
        "Amiens": "Amiens",
        "Angers": "Angers",
        "Annecy FC": "Annecy FC",
        "Auxerre": "Auxerre",
        "Bordeaux": "Bordeaux",
        "Boulogne": "Boulogne",
        "Caen": "SM Caen",
        "Clermont": "Clermont",
        "Concarneau": "Concarneau",
        "Dijon": "Dijon FCO",
        "Dijon FCO": "Dijon FCO",
        "EA Guingamp": "EA Guingamp",
        "FC Martigues": "FC Martigues",
        "Grenoble": "Grenoble",
        "Guingamp": "EA Guingamp",
        "Le Havre": "Le Havre",
        "Le Mans FC": "Le Mans",
        "Lorient": "Lorient",
        "Metz": "Metz",
        "Montpellier": "Montpellier",
        "Nancy": "Nancy",
        "Nantes": "Nantes",
        "Niort": "Niort",
        "Nîmes Olympique": "Nîmes Olympique",
        "Paris FC": "Paris FC",
        "Pau FC": "Pau FC",
        "Red Star": "Red Star",
        "Rodez AF": "Rodez AF",
        "SC Bastia": "SC Bastia",
        "SM Caen": "SM Caen",
        "Saint Etienne": "Saint Etienne",
        "Sochaux": "Sochaux",
        "Stade Lavallois": "Stade Lavallois",
        "Stade de Reims": "Stade de Reims",
        "Troyes": "Troyes",
        "US Quevilly-Rouen": "US Quevilly-Rouen",
        "USL Dunkerque": "USL Dunkerque",
        "Valenciennes": "Valenciennes",
    },
    "soccer_netherlands_eredivisie": {
        "ADO Den Haag": "ADO Den Haag",
        "AZ Alkmaar": "AZ Alkmaar",
        "Ajax": "Ajax",
        "Almere City": "Almere City",
        "Excelsior": "Excelsior",
        "FC Emmen": "FC Emmen",
        "FC Twente Enschede": "FC Twente Enschede",
        "FC Utrecht": "FC Utrecht",
        "FC Volendam": "FC Volendam",
        "FC Zwolle": "FC Zwolle",
        "Feyenoord": "Feyenoord",
        "Fortuna Sittard": "Fortuna Sittard",
        "Go Ahead Eagles": "Go Ahead Eagles",
        "Groningen": "Groningen",
        "Heerenveen": "Heerenveen",
        "Heracles Almelo": "Heracles Almelo",
        "NAC Breda": "NAC Breda",
        "NEC Nijmegen": "NEC Nijmegen",
        "PSV Eindhoven": "PSV Eindhoven",
        "RKC Waalwijk": "RKC Waalwijk",
        "SC Cambuur": "SC Cambuur",
        "SC Telstar": "SC Telstar",
        "Sparta Rotterdam": "Sparta Rotterdam",
        "Vitesse Arnhem": "Vitesse Arnhem",
        "Willem II": "Willem II",
    },
    "soccer_belgium_first_div": {
        "Anderlecht": "Anderlecht",
        "Beerschot Wilrijk": "Beerschot Wilrijk",
        "Cercle Brugge KSV": "Cercle Brugge KSV",
        "Charleroi": "Charleroi",
        "Club Brugge": "Club Brugge",
        "Dender": "Dender",
        "Eupen": "Eupen",
        "Genk": "Genk",
        "Gent": "Gent",
        "KV Kortrijk": "KV Kortrijk",
        "KV Mechelen": "KV Mechelen",
        "Leuven": "Leuven",
        "Lommel SK": "Lommel SK",
        "Oostende": "Oostende",
        "RAAL La Louvière": "RAAL La Louvière",
        "RWD Molenbeek": "RWD Molenbeek",
        "Royal Antwerp": "Royal Antwerp",
        "SK Beveren": "SK Beveren",
        "SV Zulte-Waregem": "SV Zulte-Waregem",
        "Seraing United": "Seraing United",
        "Sint Truiden": "Sint Truiden",
        "Standard Liege": "Standard Liege",
        "Union Saint-Gilloise": "Union Saint-Gilloise",
        "Waasland-Beveren": "SK Beveren",
        "Westerlo": "Westerlo",
    },
    "soccer_portugal_primeira_liga": {
        "AVS Futebol SAD": "AVS Futebol SAD",
        "Académico de Viseu": "Académico de Viseu",
        "Alverca": "Alverca",
        "Arouca": "Arouca",
        "Aves": "AVS Futebol SAD",
        "Benfica": "Benfica",
        "Boavista Porto": "Boavista Porto",
        "Braga": "Braga",
        "CF Estrela": "CF Estrela",
        "CS Maritimo": "CS Maritimo",
        "Casa Pia": "Casa Pia",
        "Chaves": "Chaves",
        "Estoril": "Estoril",
        "FC Porto": "FC Porto",
        "Famalicão": "Famalicão",
        "Gil Vicente": "Gil Vicente",
        "Moreirense FC": "Moreirense FC",
        "Nacional": "Nacional",
        "Pacos de Ferreira": "Pacos de Ferreira",
        "Portimonense": "Portimonense",
        "Rio Ave FC": "Rio Ave FC",
        "SC Farense": "SC Farense",
        "Santa Clara": "Santa Clara",
        "Sporting Lisbon": "Sporting Lisbon",
        "Tondela": "Tondela",
        "Vitória SC": "Vitória SC",
        "Vizela": "Vizela",
    },
    "soccer_turkey_super_league": {
        "Adana Demirspor": "Adana Demirspor",
        "Akhisar Belediyespor": "Akhisar Belediyespor",
        "Alanyaspor": "Alanyaspor",
        "Amed SK": "Amed SK",
        "Ankaragücü": "Ankaragücü",
        "Antalyaspor": "Antalyaspor",
        "Basaksehir": "Basaksehir",
        "Besiktas JK": "Besiktas JK",
        "Bodrum FK": "Bodrum FK",
        "Erzurum BB": "Erzurum BB",
        "Eyüpspor": "Eyüpspor",
        "Fatih Karagümrük": "Fatih Karagümrük",
        "Fenerbahce": "Fenerbahce",
        "Galatasaray": "Galatasaray",
        "Gazişehir Gaziantep": "Gazişehir Gaziantep",
        "Genclerbirligi SK": "Genclerbirligi SK",
        "Giresunspor": "Giresunspor",
        "Goztepe": "Goztepe",
        "Hatayspor": "Hatayspor",
        "Istanbulspor": "Istanbulspor",
        "Kasimpasa SK": "Kasimpasa SK",
        "Kayserispor": "Kayserispor",
        "Kocaelispor": "Kocaelispor",
        "Pendikspor": "Pendikspor",
        "Samsunspor": "Samsunspor",
        "Sivasspor": "Sivasspor",
        "Torku Konyaspor": "Torku Konyaspor",
        "Trabzonspor": "Trabzonspor",
        "Çaykur Rizespor": "Çaykur Rizespor",
        "Çorum FK": "Çorum FK",
        "Ümraniyespor": "Ümraniyespor",
    },
    "soccer_greece_super_league": {
        "AE Kifisia FC": "AE Kifisia FC",
        "AEK Athens": "AEK Athens",
        "AEL": "AEL",
        "Aris Thessaloniki": "Aris Thessaloniki",
        "Asteras Tripolis": "Asteras Tripolis",
        "Athens Kallithea FC": "Athens Kallithea FC",
        "Atromitos Athens": "Atromitos Athens",
        "Ionikos Nikea": "Ionikos Nikea",
        "Iraklis FC": "Iraklis FC",
        "Kalamata FC": "Kalamata FC",
        "Levadiakos": "Levadiakos",
        "OFI Crete": "OFI Crete",
        "Olympiakos Piraeus": "Olympiakos Piraeus",
        "PAOK Thessaloniki": "PAOK Thessaloniki",
        "PAS Giannina": "PAS Giannina",
        "PAS Lamia 1964": "PAS Lamia 1964",
        "Panathinaikos": "Panathinaikos",
        "Panetolikos Agrinio": "Panetolikos Agrinio",
        "Panserraikos FC": "Panserraikos FC",
        "Volos FC": "Volos FC",
    },
}

# football-data.co.uk's spellings (HomeTeam, AwayTeam) of the same leagues, 2022-23 to 2026-27.
BACKFILL_LEAGUE_FDUK_SPELLINGS: dict[str, dict[str, str]] = {
    "soccer_england_league1": {
        "AFC Wimbledon": "AFC Wimbledon",
        "Accrington": "Accrington Stanley",
        "Barnsley": "Barnsley",
        "Birmingham": "Birmingham City",
        "Blackpool": "Blackpool",
        "Bolton": "Bolton",
        "Bradford": "Bradford City",
        "Bristol Rvs": "Bristol Rovers",
        "Bromley": "Bromley FC",
        "Burton": "Burton Albion",
        "Cambridge": "Cambridge United",
        "Cardiff": "Cardiff",
        "Carlisle": "Carlisle United",
        "Charlton": "Charlton Athletic",
        "Cheltenham": "Cheltenham Town",
        "Crawley Town": "Crawley Town",
        "Derby": "Derby County",
        "Doncaster": "Doncaster Rovers",
        "Exeter": "Exeter City",
        "Fleetwood Town": "Fleetwood Town",
        "Forest Green": "Forest Green Rovers",
        "Huddersfield": "Huddersfield",
        "Ipswich": "Ipswich",
        "Leicester": "Leicester",
        "Leyton Orient": "Leyton Orient",
        "Lincoln": "Lincoln",
        "Luton": "Luton",
        "Mansfield": "Mansfield Town",
        "Milton Keynes Dons": "Milton Keynes Dons",
        "Morecambe": "Morecambe",
        "Northampton": "Northampton Town",
        "Notts County": "Notts County",
        "Oxford": "Oxford United",
        "Peterboro": "Peterborough United",
        "Plymouth": "Plymouth Argyle",
        "Port Vale": "Port Vale",
        "Portsmouth": "Portsmouth",
        "Reading": "Reading",
        "Rotherham": "Rotherham United",
        "Sheffield Weds": "Sheffield Wednesday",
        "Shrewsbury": "Shrewsbury Town",
        "Stevenage": "Stevenage",
        "Stockport": "Stockport County FC",
        "Wigan": "Wigan Athletic",
        "Wrexham": "Wrexham AFC",
        "Wycombe": "Wycombe Wanderers",
    },
    "soccer_england_league2": {
        "AFC Wimbledon": "AFC Wimbledon",
        "Accrington": "Accrington Stanley",
        "Barnet": "Barnet",
        "Barrow": "Barrow",
        "Bradford": "Bradford City",
        "Bristol Rvs": "Bristol Rovers",
        "Bromley": "Bromley FC",
        "Cambridge": "Cambridge United",
        "Carlisle": "Carlisle United",
        "Cheltenham": "Cheltenham Town",
        "Chesterfield": "Chesterfield FC",
        "Colchester": "Colchester United",
        "Crawley Town": "Crawley Town",
        "Crewe": "Crewe Alexandra",
        "Doncaster": "Doncaster Rovers",
        "Exeter": "Exeter City",
        "Fleetwood Town": "Fleetwood Town",
        "Forest Green": "Forest Green Rovers",
        "Gillingham": "Gillingham",
        "Grimsby": "Grimsby Town",
        "Harrogate": "Harrogate Town",
        "Hartlepool": "Hartlepool United",
        "Leyton Orient": "Leyton Orient",
        "Mansfield": "Mansfield Town",
        "Milton Keynes Dons": "Milton Keynes Dons",
        "Morecambe": "Morecambe",
        "Newport County": "Newport County",
        "Northampton": "Northampton Town",
        "Notts County": "Notts County",
        "Oldham": "Oldham Athletic",
        "Port Vale": "Port Vale",
        "Rochdale": "Rochdale",
        "Rotherham": "Rotherham United",
        "Salford": "Salford City",
        "Shrewsbury": "Shrewsbury Town",
        "Stevenage": "Stevenage",
        "Stockport": "Stockport County FC",
        "Sutton": "Sutton United",
        "Swindon": "Swindon Town",
        "Tranmere": "Tranmere Rovers",
        "Walsall": "Walsall",
        "Wrexham": "Wrexham AFC",
        "York": "York City",
    },
    "soccer_spl": {
        "Aberdeen": "Aberdeen",
        "Celtic": "Celtic",
        "Dundee": "Dundee FC",
        "Dundee United": "Dundee United",
        "Falkirk": "Falkirk F.C.",
        "Hearts": "Hearts",
        "Hibernian": "Hibernian",
        "Kilmarnock": "Kilmarnock",
        "Livingston": "Livingston",
        "Motherwell": "Motherwell",
        "Rangers": "Rangers",
        "Ross County": "Ross County",
        "St Johnstone": "St Johnstone",
        "St Mirren": "St Mirren",
    },
    "soccer_germany_bundesliga2": {
        "Bielefeld": "Arminia Bielefeld",
        "Bochum": "VfL Bochum",
        "Braunschweig": "Eintracht Braunschweig",
        "Cottbus": "FC Energie Cottbus",
        "Darmstadt": "SV Darmstadt 98",
        "Dresden": "Dynamo Dresden",
        "Elversberg": "Elversberg",
        "FC Koln": "1. FC Köln",
        "Fortuna Dusseldorf": "Fortuna Düsseldorf",
        "Greuther Furth": "Greuther Fürth",
        "Hamburg": "Hamburger SV",
        "Hannover": "Hannover 96",
        "Hansa Rostock": "Hansa Rostock",
        "Heidenheim": "1. FC Heidenheim",
        "Hertha": "Hertha Berlin",
        "Holstein Kiel": "Holstein Kiel",
        "Kaiserslautern": "1. FC Kaiserslautern",
        "Karlsruhe": "Karlsruher SC",
        "Magdeburg": "1. FC Magdeburg",
        "Nurnberg": "1. FC Nürnberg",
        "Osnabruck": "VfL Osnabrück",
        "Paderborn": "Paderborn",
        "Preußen Münster": "SC Preußen Münster",
        "Regensburg": "Jahn Regensburg",
        "Sandhausen": "SV Sandhausen",
        "Schalke 04": "Schalke",
        "St Pauli": "FC St. Pauli",
        "Ulm": "SSV Ulm 1846",
        "Wehen": "Wehen Wiesbaden",
        "Wolfsburg": "VfL Wolfsburg",
    },
    "soccer_italy_serie_b": {
        "Arezzo": "Arezzo",
        "Ascoli": "Ascoli",
        "Avellino": "Avellino",
        "Bari": "Bari",
        "Benevento": "Benevento",
        "Brescia": "Brescia",
        "Cagliari": "Cagliari",
        "Carrarese": "Carrarese",
        "Catanzaro": "US Catanzaro 1929",
        "Cesena": "Cesena FC",
        "Cittadella": "Cittadella",
        "Como": "Como",
        "Cosenza": "Cosenza",
        "Cremonese": "Cremonese",
        "Empoli": "Empoli",
        "FeralpiSalo": "Feralpisalò",
        "Frosinone": "Frosinone",
        "Genoa": "Genoa",
        "Juve Stabia": "Juve Stabia",
        "Lecco": "Lecco",
        "Mantova": "Mantova",
        "Modena": "Modena",
        "Monza": "Monza",
        "Padova": "Padova",
        "Palermo": "Palermo",
        "Parma": "Parma",
        "Perugia": "Perugia",
        "Pescara": "Pescara",
        "Pisa": "Pisa",
        "Reggiana": "Reggiana",
        "Reggina": "Reggina",
        "Salernitana": "Salernitana",
        "Sampdoria": "Sampdoria",
        "Sassuolo": "Sassuolo",
        "Spal": "SPAL",
        "Spezia": "Spezia",
        "Sudtirol": "Südtirol",
        "Ternana": "Ternana",
        "Venezia": "Venezia",
        "Verona": "Hellas Verona",
        "Vicenza": "Vicenza",
        "Virtus Entella": "Virtus Entella",
    },
    "soccer_spain_segunda_division": {
        "Alaves": "Alavés",
        "Albacete": "Albacete",
        "Alcorcon": "Alcorcón",
        "Almeria": "Almería",
        "Amorebieta": "SD Amorebieta",
        "Andorra": "Andorra CF",
        "Burgos": "Burgos CF",
        "Cadiz": "Cádiz CF",
        "Cartagena": "FC Cartagena",
        "Castellon": "CD Castellón",
        "Celta B": "Celta Fortuna",
        "Ceuta": "AD Ceuta FC",
        "Cordoba": "Córdoba",
        "Cultural Leonesa": "Cultural Leonesa",
        "Eibar": "SD Eibar",
        "Elche": "Elche CF",
        "Eldense": "CD Eldense",
        "Espanol": "Espanyol",
        "Ferrol": "Racing de Ferrol",
        "Girona": "Girona",
        "Granada": "Granada CF",
        "Huesca": "SD Huesca",
        "Ibiza": "UD Ibiza",
        "La Coruna": "Deportivo La Coruña",
        "Las Palmas": "Las Palmas",
        "Leganes": "Leganés",
        "Levante": "Levante",
        "Lugo": "Lugo",
        "Malaga": "Málaga",
        "Mallorca": "Mallorca",
        "Mirandes": "CD Mirandés",
        "Oviedo": "Oviedo",
        "Ponferradina": "SD Ponferradina",
        "Sabadell": "Sabadell FC",
        "Santander": "Racing Santander",
        "Sociedad B": "Real Sociedad B",
        "Sp Gijon": "Sporting Gijón",
        "Tenerife": "Tenerife",
        "Valladolid": "Real Valladolid",
        "Villarreal B": "Villarreal",
        "Zaragoza": "Zaragoza",
    },
    "soccer_france_ligue_two": {
        "Ajaccio": "AC Ajaccio",
        "Amiens": "Amiens",
        "Angers": "Angers",
        "Annecy": "Annecy FC",
        "Auxerre": "Auxerre",
        "Bastia": "SC Bastia",
        "Bordeaux": "Bordeaux",
        "Boulogne": "Boulogne",
        "Caen": "SM Caen",
        "Clermont": "Clermont",
        "Concarneau": "Concarneau",
        "Dijon": "Dijon FCO",
        "Dunkerque": "USL Dunkerque",
        "Grenoble": "Grenoble",
        "Guingamp": "EA Guingamp",
        "Laval": "Stade Lavallois",
        "Le Havre": "Le Havre",
        "Le Mans": "Le Mans",
        "Lorient": "Lorient",
        "Martigues": "FC Martigues",
        "Metz": "Metz",
        "Montpellier": "Montpellier",
        "Nancy": "Nancy",
        "Nantes": "Nantes",
        "Nimes": "Nîmes Olympique",
        "Niort": "Niort",
        "Paris FC": "Paris FC",
        "Pau FC": "Pau FC",
        "Quevilly Rouen": "US Quevilly-Rouen",
        "Red Star": "Red Star",
        "Reims": "Stade de Reims",
        "Rodez": "Rodez AF",
        "Sochaux": "Sochaux",
        "St Etienne": "Saint Etienne",
        "Troyes": "Troyes",
        "Valenciennes": "Valenciennes",
    },
    "soccer_netherlands_eredivisie": {
        "AZ Alkmaar": "AZ Alkmaar",
        "Ajax": "Ajax",
        "Almere City": "Almere City",
        "Cambuur": "SC Cambuur",
        "Den Haag": "ADO Den Haag",
        "Excelsior": "Excelsior",
        "FC Emmen": "FC Emmen",
        "Feyenoord": "Feyenoord",
        "For Sittard": "Fortuna Sittard",
        "Go Ahead Eagles": "Go Ahead Eagles",
        "Groningen": "Groningen",
        "Heerenveen": "Heerenveen",
        "Heracles": "Heracles Almelo",
        "NAC Breda": "NAC Breda",
        "Nijmegen": "NEC Nijmegen",
        "PSV Eindhoven": "PSV Eindhoven",
        "Sparta Rotterdam": "Sparta Rotterdam",
        "Telstar": "SC Telstar",
        "Twente": "FC Twente Enschede",
        "Utrecht": "FC Utrecht",
        "Vitesse": "Vitesse Arnhem",
        "Volendam": "FC Volendam",
        "Waalwijk": "RKC Waalwijk",
        "Willem II": "Willem II",
        "Zwolle": "FC Zwolle",
    },
    "soccer_belgium_first_div": {
        "Anderlecht": "Anderlecht",
        "Antwerp": "Royal Antwerp",
        "Beerschot VA": "Beerschot Wilrijk",
        "Beveren": "SK Beveren",
        "Cercle Brugge": "Cercle Brugge KSV",
        "Charleroi": "Charleroi",
        "Club Brugge": "Club Brugge",
        "Dender": "Dender",
        "Eupen": "Eupen",
        "Genk": "Genk",
        "Gent": "Gent",
        "Kortrijk": "KV Kortrijk",
        "Lommel SK": "Lommel SK",
        "Mechelen": "KV Mechelen",
        "Oostende": "Oostende",
        "Oud-Heverlee Leuven": "Leuven",
        "RAAL La Louviere": "RAAL La Louvière",
        "RWD Molenbeek": "RWD Molenbeek",
        "Seraing": "Seraing United",
        "St Truiden": "Sint Truiden",
        "St. Gilloise": "Union Saint-Gilloise",
        "Standard": "Standard Liege",
        "Waregem": "SV Zulte-Waregem",
        "Westerlo": "Westerlo",
    },
    "soccer_portugal_primeira_liga": {
        "AVS": "AVS Futebol SAD",
        "Academico Viseu": "Académico de Viseu",
        "Alverca": "Alverca",
        "Arouca": "Arouca",
        "Benfica": "Benfica",
        "Boavista": "Boavista Porto",
        "Casa Pia": "Casa Pia",
        "Chaves": "Chaves",
        "Estoril": "Estoril",
        "Estrela": "CF Estrela",
        "Famalicao": "Famalicão",
        "Farense": "SC Farense",
        "Gil Vicente": "Gil Vicente",
        "Guimaraes": "Vitória SC",
        "Maritimo": "CS Maritimo",
        "Moreirense": "Moreirense FC",
        "Nacional": "Nacional",
        "Pacos Ferreira": "Pacos de Ferreira",
        "Portimonense": "Portimonense",
        "Porto": "FC Porto",
        "Rio Ave": "Rio Ave FC",
        "Santa Clara": "Santa Clara",
        "Sp Braga": "Braga",
        "Sp Lisbon": "Sporting Lisbon",
        "Tondela": "Tondela",
        "Vizela": "Vizela",
    },
    "soccer_turkey_super_league": {
        "Ad. Demirspor": "Adana Demirspor",
        "Alanyaspor": "Alanyaspor",
        "Amedspor": "Amed SK",
        "Ankaragucu": "Ankaragücü",
        "Antalyaspor": "Antalyaspor",
        "Besiktas": "Besiktas JK",
        "Bodrumspor": "Bodrum FK",
        "Buyuksehyr": "Basaksehir",
        "Corum": "Çorum FK",
        "Erzurumspor": "Erzurum BB",
        "Eyupspor": "Eyüpspor",
        "Fenerbahce": "Fenerbahce",
        "Galatasaray": "Galatasaray",
        "Gaziantep": "Gazişehir Gaziantep",
        "Genclerbirligi": "Genclerbirligi SK",
        "Giresunspor": "Giresunspor",
        "Goztep": "Goztepe",
        "Hatayspor": "Hatayspor",
        "Istanbulspor": "Istanbulspor",
        "Karagumruk": "Fatih Karagümrük",
        "Kasimpasa": "Kasimpasa SK",
        "Kayserispor": "Kayserispor",
        "Kocaelispor": "Kocaelispor",
        "Konyaspor": "Torku Konyaspor",
        "Pendikspor": "Pendikspor",
        "Rizespor": "Çaykur Rizespor",
        "Samsunspor": "Samsunspor",
        "Sivasspor": "Sivasspor",
        "Trabzonspor": "Trabzonspor",
        "Umraniyespor": "Ümraniyespor",
    },
    "soccer_greece_super_league": {
        "AEK": "AEK Athens",
        "Aris": "Aris Thessaloniki",
        "Asteras Tripolis": "Asteras Tripolis",
        "Athens Kallithea": "Athens Kallithea FC",
        "Atromitos": "Atromitos Athens",
        "Giannina": "PAS Giannina",
        "Ionikos": "Ionikos Nikea",
        "Iraklis": "Iraklis FC",
        "Kalamata": "Kalamata FC",
        "Kifisia": "AE Kifisia FC",
        "Lamia": "PAS Lamia 1964",
        "Larisa": "AEL",
        "Levadeiakos": "Levadiakos",
        "OFI Crete": "OFI Crete",
        "Olympiakos": "Olympiakos Piraeus",
        "PAOK": "PAOK Thessaloniki",
        "Panathinaikos": "Panathinaikos",
        "Panetolikos": "Panetolikos Agrinio",
        "Panserraikos": "Panserraikos FC",
        "Volos NFC": "Volos FC",
    },
}


class TestBackfillLeagueSpellings:
    @pytest.mark.parametrize("sport", list(BACKFILL_LEAGUE_ODDS_API_SPELLINGS))
    def test_each_odds_api_spelling_maps_to_a_league_team(self, sport: str) -> None:
        for spelling, canonical in BACKFILL_LEAGUE_ODDS_API_SPELLINGS[sport].items():
            assert normalize_team_name(spelling) == canonical
            assert canonical in LEAGUE_TEAMS[sport]

    @pytest.mark.parametrize("sport", list(BACKFILL_LEAGUE_FDUK_SPELLINGS))
    def test_each_football_data_spelling_maps_to_a_league_team(self, sport: str) -> None:
        for spelling, canonical in BACKFILL_LEAGUE_FDUK_SPELLINGS[sport].items():
            assert normalize_team_name(spelling) == canonical
            assert canonical in LEAGUE_TEAMS[sport]


# The Odds API's and football-data.co.uk's spellings of the 2021-22 clubs (and Barnsley in
# 2022-23) that a league's list lacked, with the league's canonical name for each. The Odds API
# ones are the refused spellings of the historical events sweep of 2026-12-05 (issue 1000); the
# football-data.co.uk ones are the refused names of its 2021-22 CSVs on 2026-12-04.
SEASON_2021_22_SPELLINGS: dict[str, dict[str, str]] = {
    "soccer_efl_champ": {
        "Barnsley": "Barnsley",
        "Bournemouth": "Bournemouth",
        "Fulham": "Fulham",
        "Nottingham Forest": "Nottingham",
        "Nott'm Forest": "Nottingham",
        "Peterborough United": "Peterborough United",
        "Peterboro": "Peterborough United",
    },
    "soccer_england_league1": {
        "Crewe Alexandra": "Crewe Alexandra",
        "Crewe": "Crewe Alexandra",
        "Gillingham": "Gillingham",
        "Sunderland": "Sunderland",
    },
    "soccer_england_league2": {
        "Scunthorpe United": "Scunthorpe United",
        "Scunthorpe": "Scunthorpe United",
    },
    "soccer_germany_bundesliga": {
        "Arminia Bielefeld": "Arminia Bielefeld",
        "Bielefeld": "Arminia Bielefeld",
        "Greuther Fürth": "Greuther Fürth",
        "Greuther Furth": "Greuther Fürth",
    },
    "soccer_germany_bundesliga2": {
        "Erzgebirge Aue": "Erzgebirge Aue",
        "FC Ingolstadt 04": "FC Ingolstadt 04",
        "Ingolstadt": "FC Ingolstadt 04",
        "Werder Bremen": "Werder Bremen",
    },
    "soccer_italy_serie_a": {"FC Internazionale": "Inter Milan"},
    "soccer_italy_serie_b": {
        "Alessandria": "Alessandria",
        "Crotone": "Crotone",
        "Pordenone": "Pordenone",
    },
    "soccer_spain_segunda_division": {
        "CF Fuenlabrada": "CF Fuenlabrada",
        "Fuenlabrada": "CF Fuenlabrada",
    },
    "soccer_france_ligue_one": {"Bordeaux": "Bordeaux"},
    "soccer_france_ligue_two": {"Toulouse": "Toulouse"},
    "soccer_portugal_primeira_liga": {"Belenenses": "Belenenses"},
    "soccer_turkey_super_league": {
        "Altay Izmir": "Altay Izmir",
        "Altay": "Altay Izmir",
        "Yeni Malatyaspor": "Yeni Malatyaspor",
    },
    "soccer_greece_super_league": {"Apollon": "Apollon Smyrnis"},
    "baseball_mlb": {"Cleveland Indians": "Cleveland Guardians"},
}

# Listed under a league that does not play them: the Odds API files Auxerre v Rennes under Ligue 2
# 2023-24 (Paris Saint Germain and Rennes are Ligue 1 clubs). Adding either to the league would
# store a game of another league as its own.
MISFILED_SPELLINGS: dict[str, list[str]] = {
    "soccer_france_ligue_two": ["Paris Saint Germain", "Rennes"],
}


class TestSeason2021To22Spellings:
    @pytest.mark.parametrize("sport", list(SEASON_2021_22_SPELLINGS))
    def test_each_spelling_resolves_through_league_team(self, sport: str) -> None:
        for spelling, canonical in SEASON_2021_22_SPELLINGS[sport].items():
            assert league_team(sport, spelling) == canonical

    @pytest.mark.parametrize("sport", list(MISFILED_SPELLINGS))
    def test_a_misfiled_game_stays_refused(self, sport: str) -> None:
        for spelling in MISFILED_SPELLINGS[sport]:
            with pytest.raises(UnknownTeam):
                league_team(sport, spelling)


SEGUNDA = "soccer_spain_segunda_division"
LA_LIGA = "soccer_spain_la_liga"


class TestLeagueScopedAliases:
    """The Odds API lists Celta B, the reserve side, as "Celta Vigo" in the Segunda 2026-27."""

    def test_celta_vigo_is_celta_b_in_the_segunda(self) -> None:
        assert league_team(SEGUNDA, "Celta Vigo") == "Celta Fortuna"
        assert league_team_name("Celta Vigo", SEGUNDA) == "Celta Fortuna"

    def test_the_scoped_alias_ignores_case_and_spacing(self) -> None:
        assert league_team(SEGUNDA, " celta  vigo ") == "Celta Fortuna"

    def test_celta_vigo_is_the_la_liga_club_in_la_liga(self) -> None:
        assert league_team(LA_LIGA, "Celta Vigo") == "Celta Vigo"
        assert league_team_name("Celta Vigo", LA_LIGA) == "Celta Vigo"

    @pytest.mark.parametrize("sport_key", ["soccer_epl", "soccer_italy_serie_b"])
    def test_every_other_league_keeps_the_global_name(self, sport_key: str) -> None:
        assert league_team_name("Celta Vigo", sport_key) == "Celta Vigo"

    def test_the_global_map_keeps_celta_vigo_the_la_liga_club(self) -> None:
        assert normalize_team_name("Celta Vigo") == "Celta Vigo"

    def test_the_segunda_still_reads_its_other_names_globally(self) -> None:
        assert league_team(SEGUNDA, "Celta B") == "Celta Fortuna"
        assert league_team(SEGUNDA, "Cadiz") == "Cádiz CF"

    def test_the_la_liga_club_is_not_a_segunda_team_under_its_own_name(self) -> None:
        assert "Celta Vigo" not in LEAGUE_TEAMS[SEGUNDA]

    def test_every_scoped_alias_names_a_team_of_its_league(self) -> None:
        stray = {
            (sport_key, alias, canonical)
            for sport_key, aliases in LEAGUE_TEAM_ALIASES.items()
            for alias, canonical in aliases.items()
            if canonical not in LEAGUE_TEAMS[sport_key]
        }
        assert stray == set()

    def test_the_odds_api_event_of_celta_b_is_stored_under_the_segunda_name(self) -> None:
        event = parse_api_event(
            {
                "id": "abc",
                "sport_key": SEGUNDA,
                "sport_title": "La Liga 2 - Spain",
                "commence_time": "2026-08-15T17:30:00Z",
                "home_team": "Cádiz CF",
                "away_team": "Celta Vigo",
            }
        )

        assert event.away_team == "Celta Fortuna"

    def test_the_odds_api_event_of_the_la_liga_club_is_unchanged(self) -> None:
        event = parse_api_event(
            {
                "id": "abc",
                "sport_key": LA_LIGA,
                "commence_time": "2026-08-15T17:30:00Z",
                "home_team": "Celta Vigo",
                "away_team": "Levante",
            }
        )

        assert event.home_team == "Celta Vigo"

    def test_the_three_way_prices_of_celta_b_are_labelled_with_the_segunda_name(self) -> None:
        raw = {
            "bookmakers": [
                {
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Cádiz CF", "price": 2.0},
                                {"name": "Draw", "price": 3.2},
                                {"name": "Celta Vigo", "price": 3.6},
                            ],
                        }
                    ]
                }
            ]
        }

        segunda = relabel_three_way_markets(raw, SEGUNDA)
        la_liga = relabel_three_way_markets(raw, LA_LIGA)

        assert segunda["bookmakers"][0]["markets"][0]["outcomes"][-1]["name"] == "Celta Fortuna"
        assert la_liga["bookmakers"][0]["markets"][0]["outcomes"][-1]["name"] == "Celta Vigo"


class TestLeagueScopedAliasesInEnvelopes:
    """Only an ``h2h`` quoting a Draw is relabelled, so the Betfair lay side and the spreads of an
    Odds API envelope reach ``expand_envelope`` with the raw "Celta Vigo"."""

    ENVELOPE = {
        "bookmakers": [
            {
                "key": "betfair_ex_uk",
                "markets": [
                    {
                        "key": "h2h_lay",
                        "outcomes": [
                            {"name": "Cadiz", "price": 2.1},
                            {"name": "Celta Vigo", "price": 3.7},
                        ],
                    },
                    {
                        "key": "spreads",
                        "outcomes": [
                            {"name": "Cadiz", "price": 1.9, "point": -0.5},
                            {"name": "Celta Vigo", "price": 1.95, "point": 0.5},
                        ],
                    },
                ],
            }
        ]
    }

    def unmatched(self, sport_key: str | None, away: str) -> list[str]:
        expanded = expand_envelope(self.ENVELOPE, Source.ODDS_API, "Cádiz CF", away, sport_key)
        return [issue.description for issue in expanded.issues]

    def test_the_segunda_matches_celta_vigo_to_its_celta_b_event(self) -> None:
        assert self.unmatched(SEGUNDA, "Celta Fortuna") == []

    def test_la_liga_leaves_celta_vigo_to_the_la_liga_club(self) -> None:
        assert self.unmatched(LA_LIGA, "Celta Vigo") == []


class TestLeagueScopedAliasesInTheResolver:
    @pytest.mark.asyncio
    async def test_the_odds_api_listing_matches_the_event_stored_under_celta_b(
        self, test_session
    ) -> None:
        test_session.add(
            Event(
                id=1,
                sport_key=SEGUNDA,
                sport_title="La Liga 2 - Spain",
                commence_time=datetime(2026, 8, 15, 17, 30, tzinfo=UTC),
                home_team="Cádiz CF",
                away_team="Celta Fortuna",
                status=EventStatus.SCHEDULED,
            )
        )
        await test_session.flush()

        found = await _resolve(
            test_session,
            "Cádiz CF",
            "Celta Vigo",
            datetime(2026, 8, 15, 17, 30, tzinfo=UTC),
            sport_key=SEGUNDA,
        )

        assert found == (1, False)

    @pytest.mark.asyncio
    async def test_celta_fortuna_under_la_liga_is_dropped_as_an_unknown_team(
        self, test_session
    ) -> None:
        game = GameRow("Levante", "Celta Fortuna", datetime(2026, 8, 15, 17, 30, tzinfo=UTC))

        dropped = await LiveEventFinder(LA_LIGA, LA_LIGA, {}).resolve(
            test_session, game, Source.ODDSPORTAL, None
        )

        assert isinstance(dropped, DroppedGame)
        assert dropped.reason is SkipReason.UNKNOWN_TEAM
