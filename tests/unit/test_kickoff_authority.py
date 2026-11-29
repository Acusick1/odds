"""The per-sport kick-off authority order."""

from __future__ import annotations

import pytest
from odds_core.sports import SUPPORTED_SPORTS, SportKey
from odds_core.vocabulary import Source
from odds_lambda.storage.event_kickoff import (
    IN_PLAY_START_SOURCES,
    KICKOFF_AUTHORITY,
    PLAYED_START_SOURCES,
)


class TestKickoffAuthorityOrder:
    @pytest.mark.parametrize(
        ("sport", "order"),
        [
            ("baseball_mlb", (Source.MLB_STATS_API,)),
            ("soccer_epl", (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK)),
            (
                "soccer_efl_champ",
                (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK, Source.ESPN),
            ),
            (
                "soccer_spain_la_liga",
                (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK, Source.ESPN),
            ),
            (
                "soccer_italy_serie_a",
                (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK, Source.ESPN),
            ),
            (
                "soccer_germany_bundesliga",
                (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK, Source.ESPN),
            ),
            (
                "soccer_france_ligue_one",
                (Source.ODDSPORTAL, Source.ODDS_API, Source.FOOTBALL_DATA_UK, Source.ESPN),
            ),
            ("soccer_england_league1", (Source.ODDS_API, Source.FOOTBALL_DATA_UK)),
            ("basketball_nba", (Source.ESPN, Source.ODDSPORTAL, Source.ODDS_API)),
        ],
    )
    def test_order_per_sport(self, sport: SportKey, order: tuple[Source, ...]) -> None:
        assert KICKOFF_AUTHORITY[sport] == order

    @pytest.mark.parametrize(
        ("sport", "unranked"),
        [
            ("soccer_epl", {Source.BETFAIR, Source.POLYMARKET, Source.ESPN}),
            ("basketball_nba", {Source.BETFAIR, Source.POLYMARKET}),
        ],
    )
    def test_sources_without_a_stored_kickoff_are_left_out(
        self, sport: SportKey, unranked: set[Source]
    ) -> None:
        assert not unranked & set(KICKOFF_AUTHORITY[sport])

    def test_every_sport_has_an_order(self) -> None:
        assert set(KICKOFF_AUTHORITY) == set(SUPPORTED_SPORTS)

    def test_espn_ranks_first_for_nba_only(self) -> None:
        assert KICKOFF_AUTHORITY["basketball_nba"][0] is Source.ESPN
        assert Source.ESPN not in KICKOFF_AUTHORITY["soccer_epl"]

    def test_football_data_uk_ranks_last_for_epl_only(self) -> None:
        assert KICKOFF_AUTHORITY["soccer_epl"][-1] is Source.FOOTBALL_DATA_UK
        assert Source.FOOTBALL_DATA_UK not in KICKOFF_AUTHORITY["basketball_nba"]

    def test_no_source_repeats_within_an_order(self) -> None:
        for order in KICKOFF_AUTHORITY.values():
            assert len(set(order)) == len(order)


class TestPlayedStartSources:
    def test_the_mlb_stats_api_and_football_data_uk_date_games_by_when_played(self) -> None:
        assert PLAYED_START_SOURCES == {Source.MLB_STATS_API, Source.FOOTBALL_DATA_UK}


class TestInPlayStartSources:
    def test_the_odds_api_lists_a_game_under_way_at_its_actual_start(self) -> None:
        assert IN_PLAY_START_SOURCES == {Source.ODDS_API}
