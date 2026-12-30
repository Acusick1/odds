"""Tests for the frozen popular-club attendance ranking."""

from __future__ import annotations

from odds_analytics.cell_selection import FOOTBALL_LEAGUES
from odds_core.league_teams import LEAGUE_TEAMS
from odds_lambda.candidate_rules.code_hash import closure
from odds_lambda.candidate_rules.popular_clubs import HOME_ATTENDANCE_2018_19, NOT_IN_SOURCE

STORED_TEAMS = frozenset().union(*(LEAGUE_TEAMS[league] for league in FOOTBALL_LEAGUES))


class TestPopularClubRanking:
    def test_every_stored_team_has_a_row_or_is_marked_missing(self) -> None:
        assert len(FOOTBALL_LEAGUES) == 18
        unranked = STORED_TEAMS - HOME_ATTENDANCE_2018_19.keys() - NOT_IN_SOURCE
        assert not unranked, sorted(unranked)

    def test_no_team_is_both_listed_and_missing(self) -> None:
        assert not HOME_ATTENDANCE_2018_19.keys() & NOT_IN_SOURCE

    def test_every_name_is_a_stored_team(self) -> None:
        unknown = (HOME_ATTENDANCE_2018_19.keys() | NOT_IN_SOURCE) - STORED_TEAMS
        assert not unknown, sorted(unknown)

    def test_each_source_club_ranks_one_stored_team(self) -> None:
        source_names = [club.name for club in HOME_ATTENDANCE_2018_19.values()]
        assert len(source_names) == len(set(source_names))

    def test_averages_are_positive(self) -> None:
        assert all(club.average > 0 for club in HOME_ATTENDANCE_2018_19.values())

    def test_a_rule_importing_the_ranking_hashes_it(self) -> None:
        root = "odds_lambda.candidate_rules.popular_clubs.HOME_ATTENDANCE_2018_19"
        assert "odds_lambda.candidate_rules.popular_clubs" in closure([root])
