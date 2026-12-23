"""Cell selection: each round's blocks and seed, eligibility, the interval, the pick and its
tie-breaks, what it refuses, and the command."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import numpy as np
import pytest
import yaml
from odds_analytics import cell_selection as cs
from odds_analytics import holdout
from odds_analytics.candidate_report import ScoredBet
from odds_analytics.retail_ev_metrics import _resample_counts
from odds_cli.main import app
from odds_core.vocabulary import Source
from typer.testing import CliRunner

from tests.unit.conftest import HOLDOUT_GRID, STEM, preregistration

RUNNER = CliRunner(env={"COLUMNS": "250"})
SIX_LEAGUES = list(cs.SIX_LEAGUES)
EPL_2022_24, EPL_2024_26, FIVE_2024_25 = cs.ROUND_ONE.blocks
SEED = cs.ROUND_ONE.seed


def bet(
    event_id: int, ev: float | None, price: float = 2.0, power: float | None = None
) -> ScoredBet:
    when = datetime(2025, 1, 1, tzinfo=UTC) + timedelta(hours=event_id)
    return ScoredBet(
        candidate_name="idea",
        candidate_version=1,
        event_id=event_id,
        commence_time=when,
        stake=1.0,
        pnl=0.0,
        price_decimal=price,
        p_close=None if ev is None else (1 + ev) / price,
        placed_at=when - timedelta(hours=1),
        close_grace=timedelta(days=7),
        sport_key="soccer_epl",
        selection="home",
        line=None,
        bookmaker="bet365",
        p_close_power=None if ev is None else (1 + (ev if power is None else power)) / price,
        close_source=None if ev is None else Source.BETFAIR,
        estimated_ev=None,
    )


def replay(
    index: int, *blocks: tuple[cs.Block, Sequence[ScoredBet]], cell: dict[str, object] | None = None
) -> cs.CellReplay:
    return cs.CellReplay(
        index, cell or {"threshold": index}, tuple((b, tuple(bets)) for b, bets in blocks)
    )


def cell_score(index: int, lower: float, mean: float, events: int) -> cs.CellScore:
    return cs.CellScore(
        index=index,
        cell={"threshold": index},
        bets=100,
        events=events,
        blocks=(),
        mean_ev=mean,
        lower_bound=lower,
        upper_bound=mean + (mean - lower),
        power_mean_ev=None,
        eligible=True,
        closes={},
    )


ROUND_TWO_LINK = "https://github.com/Acusick1/odds/issues/975#issuecomment-7410049481"


class TestRoundOneBlocks:
    def test_six_leagues_have_the_three_blocks(self) -> None:
        assert cs.ROUND_ONE.development_blocks(SIX_LEAGUES) == list(cs.ROUND_ONE.blocks)

    def test_each_block_is_limited_to_the_files_leagues(self) -> None:
        blocks = cs.ROUND_ONE.development_blocks(["soccer_epl", "soccer_italy_serie_a"])

        assert [(b.name, b.leagues) for b in blocks] == [
            ("EPL 2022-24", ("soccer_epl",)),
            ("EPL 2024-26", ("soccer_epl",)),
            ("five leagues 2024-25", ("soccer_italy_serie_a",)),
        ]

    def test_a_block_with_none_of_the_files_leagues_is_left_out(self) -> None:
        (block,) = cs.ROUND_ONE.development_blocks(["soccer_spain_la_liga"])

        assert (block.name, block.days()) == (
            "five leagues 2024-25",
            {"soccer_spain_la_liga": [(date(2024, 8, 1), date(2025, 7, 31))]},
        )

    def test_round_one_draws_its_interval_with_seed_821(self) -> None:
        assert cs.ROUND_ONE.seed == 821


class TestRoundTwoBlocks:
    def test_round_two_draws_its_interval_with_seed_975(self) -> None:
        assert cs.ROUND_TWO.seed == 975

    def test_a_football_file_gets_the_three_football_blocks(self) -> None:
        blocks = cs.ROUND_TWO.development_blocks(cs.FOOTBALL_LEAGUES)

        assert [b.name for b in blocks] == [
            "football 2021-24",
            "six leagues 2024-26",
            "twelve leagues 2024-25",
        ]
        assert set(blocks[0].leagues) == set(cs.FOOTBALL_LEAGUES) and len(cs.FOOTBALL_LEAGUES) == 18

    def test_six_leagues_2024_26_runs_epl_a_season_longer_than_the_other_five(self) -> None:
        _, six, _ = cs.ROUND_TWO.development_blocks(cs.FOOTBALL_LEAGUES)

        ranges = six.days()
        assert ranges["soccer_epl"] == [(date(2024, 8, 1), date(2026, 7, 31))]
        assert {lg: ranges[lg] for lg in holdout.FIVE_LEAGUES} == {
            lg: [(date(2024, 8, 1), date(2025, 7, 31))] for lg in holdout.FIVE_LEAGUES
        }
        assert set(ranges) == set(SIX_LEAGUES)

    def test_a_segment_with_none_of_the_files_leagues_is_left_out(self) -> None:
        blocks = cs.ROUND_TWO.development_blocks(["soccer_italy_serie_a"])

        assert [(b.name, b.days()) for b in blocks] == [
            (
                "football 2021-24",
                {"soccer_italy_serie_a": [(date(2021, 8, 1), date(2024, 7, 31))]},
            ),
            (
                "six leagues 2024-26",
                {"soccer_italy_serie_a": [(date(2024, 8, 1), date(2025, 7, 31))]},
            ),
        ]

    def test_an_nba_file_gets_the_three_nba_blocks(self) -> None:
        blocks = cs.ROUND_TWO.development_blocks(["basketball_nba"])

        assert [(b.name, b.days()["basketball_nba"]) for b in blocks] == [
            ("NBA 2020-23", [(date(2020, 12, 1), date(2023, 7, 31))]),
            ("NBA 2023-25", [(date(2023, 8, 1), date(2025, 7, 31))]),
            ("NBA 2026-27", [(date(2026, 7, 1), date(2026, 12, 3))]),
        ]

    def test_an_mlb_file_gets_the_three_mlb_blocks(self) -> None:
        blocks = cs.ROUND_TWO.development_blocks(["baseball_mlb"])

        assert [(b.name, b.days()["baseball_mlb"]) for b in blocks] == [
            ("MLB 2021-22", [(date(2021, 1, 1), date(2022, 12, 31))]),
            ("MLB 2023-24", [(date(2023, 1, 1), date(2024, 12, 31))]),
            ("MLB 2025", [(date(2025, 1, 1), date(2025, 12, 31))]),
        ]


class TestRules:
    def test_each_rule_is_keyed_by_its_link(self) -> None:
        assert cs.RULES == {
            "https://github.com/Acusick1/odds/issues/821#issuecomment-6769611091": cs.ROUND_ONE,
            ROUND_TWO_LINK: cs.ROUND_TWO,
        }

    @pytest.mark.parametrize("rule", [cs.ROUND_ONE, cs.ROUND_TWO], ids=["round 1", "round 2"])
    def test_no_block_touches_the_sealed_holdout(self, rule: cs.SelectionRule) -> None:
        for block in rule.blocks:
            for league, ranges in block.days().items():
                for start, end in ranges:
                    assert holdout.intersecting(league, start, end) == [], (block.name, league)

    def test_every_committed_grid_file_links_to_a_rule(self) -> None:
        directory = Path(__file__).resolve().parents[2] / "candidates" / "preregistrations"
        links = {yaml.safe_load(p.read_text())["selection_rule"] for p in directory.glob("*.yaml")}

        assert links <= set(cs.RULES)


class TestEligibility:
    def blocks(self, *pairs: tuple[int, float | None]) -> list[cs.BlockScore]:
        return [cs.BlockScore(f"b{i}", n, mean) for i, (n, mean) in enumerate(pairs)]

    def test_fifty_bets_in_thirty_events_positive_in_every_block_is_eligible(self) -> None:
        assert cs.is_eligible(50, 30, self.blocks((30, 0.01), (20, 0.02)))

    def test_under_fifty_bets_is_not(self) -> None:
        assert not cs.is_eligible(49, 30, self.blocks((49, 0.05)))

    def test_under_thirty_events_is_not(self) -> None:
        assert not cs.is_eligible(50, 29, self.blocks((50, 0.05)))

    @pytest.mark.parametrize("mean", [0.0, -0.01])
    def test_a_block_of_twenty_bets_without_positive_mean_ev_is_not(self, mean: float) -> None:
        assert not cs.is_eligible(60, 40, self.blocks((40, 0.05), (20, mean)))

    def test_a_block_under_twenty_bets_may_lose(self) -> None:
        assert cs.is_eligible(60, 40, self.blocks((41, 0.05), (19, -0.5), (0, None)))

    def test_bets_without_a_close_do_not_count(self) -> None:
        bets = [bet(i, 0.05) for i in range(49)] + [bet(100 + i, None) for i in range(10)]

        score = cs.score_cell(replay(0, (EPL_2024_26, bets)), False, SEED)

        assert (score.bets, score.events, score.eligible) == (49, 49, False)

    def test_bets_are_counted_by_the_source_of_their_close(self) -> None:
        substituted = [
            dataclasses.replace(bet(i, 0.05), close_source=Source.ODDS_API) for i in range(3)
        ]
        bets = [bet(10, 0.05), *substituted, bet(20, None)]

        score = cs.score_cell(replay(0, (EPL_2024_26, bets)), False, SEED)

        assert score.closes == {Source.BETFAIR: 1, Source.ODDS_API: 3}

    def test_events_are_counted_across_blocks(self) -> None:
        epl = [bet(i // 2, 0.05) for i in range(40)]
        five = [bet(1000 + i, 0.05) for i in range(10)]

        score = cs.score_cell(replay(0, (EPL_2024_26, epl), (FIVE_2024_25, five)), False, SEED)

        assert (score.bets, score.events, score.eligible) == (50, 30, True)
        assert [(b.name, b.bets) for b in score.blocks] == [
            ("EPL 2024-26", 40),
            ("five leagues 2024-25", 10),
        ]

    def test_a_losing_block_makes_a_winning_pool_ineligible(self) -> None:
        good = [bet(i, 0.2) for i in range(60)]
        bad = [bet(1000 + i, -0.05) for i in range(20)]

        score = cs.score_cell(replay(0, (EPL_2024_26, good), (FIVE_2024_25, bad)), False, SEED)

        assert score.mean_ev is not None and score.mean_ev > 0
        assert not score.eligible


class TestInterval:
    def test_a_constant_sample_has_its_ev_as_the_bound(self) -> None:
        assert cs.lower_bound([bet(i, 0.03) for i in range(40)], SEED) == pytest.approx(0.03)

    def test_two_events_of_opposite_ev_have_the_worst_resample_as_the_bound(self) -> None:
        # Resamples of two events give means -1, 0 and +1 with probabilities 1/4, 1/2, 1/4.
        assert cs.lower_bound([bet(1, 1.0), bet(2, -1.0)], SEED) == pytest.approx(-1.0)

    def test_an_events_bets_are_resampled_together_and_weigh_by_count(self) -> None:
        # Event 1 holds three bets of +1, event 2 one of -1: a resample of both events twice
        # over has mean (3 - 1) / 4; the worst, event 2 twice, has -1.
        sample = [bet(1, 1.0), bet(1, 1.0), bet(1, 1.0), bet(2, -1.0)]

        assert cs.lower_bound(sample, SEED) == pytest.approx(-1.0)
        assert cs.score_cell(replay(0, (EPL_2024_26, sample)), False, SEED).mean_ev == 0.5

    def test_a_resample_weighs_each_event_by_its_bets_not_its_mean(self) -> None:
        # Uneven events, where weighting by bets and averaging event means give other bounds.
        sample = [bet(e, 0.1) for e in range(10) for _ in range(e + 1)] + [
            bet(100 + e, -0.2) for e in range(10)
        ]
        events = sorted({b.event_id for b in sample})
        totals = np.array([sum(b.ev for b in sample if b.event_id == e) for e in events])
        sizes = np.array([sum(b.event_id == e for b in sample) for e in events], dtype=float)
        counts = _resample_counts(len(events), cs.RESAMPLES, SEED)
        by_bets = float(np.quantile((counts @ totals) / (counts @ sizes), 0.05))
        by_events = float(np.quantile((counts @ (totals / sizes)) / counts.sum(axis=1), 0.05))

        assert by_bets != pytest.approx(by_events, abs=1e-3)
        assert cs.lower_bound(sample, SEED) == pytest.approx(by_bets)

    def test_a_fixed_sample_gives_its_known_bound(self) -> None:
        sample = [bet(i, ((i * 37) % 21 - 8) / 100) for i in range(60)]

        assert cs.lower_bound(sample, SEED) == pytest.approx(0.007, abs=1e-12)

    def test_the_bound_does_not_depend_on_the_order_of_the_bets(self) -> None:
        sample = [bet(i, ((i * 37) % 21 - 8) / 100) for i in range(60)]

        assert cs.lower_bound(sample[::-1], SEED) == cs.lower_bound(sample, SEED)


class TestPick:
    def test_the_highest_lower_bound_wins(self) -> None:
        cells = [cell_score(0, 0.01, 0.09, 90), cell_score(1, 0.02, 0.03, 30)]

        assert cs.pick(cells) == cells[1]

    def test_a_tied_bound_goes_to_the_higher_mean_ev(self) -> None:
        cells = [cell_score(0, 0.02, 0.03, 90), cell_score(1, 0.02, 0.04, 30)]

        assert cs.pick(cells) == cells[1]

    def test_a_tied_bound_and_mean_go_to_more_events(self) -> None:
        cells = [cell_score(0, 0.02, 0.04, 30), cell_score(1, 0.02, 0.04, 31)]

        assert cs.pick(cells) == cells[1]

    def test_a_full_tie_goes_to_grid_order(self) -> None:
        cells = [cell_score(i, 0.02, 0.04, 30) for i in range(3)]

        assert cs.pick(cells[::-1]) == cells[0]

    def test_an_ineligible_cell_is_never_picked(self) -> None:
        cells = [
            dataclasses.replace(cell_score(0, 0.5, 0.6, 99), eligible=False),
            cell_score(1, 0.01, 0.02, 30),
        ]

        assert cs.pick(cells) == cells[1]

    def test_no_eligible_cell_picks_none(self) -> None:
        assert cs.pick([dataclasses.replace(cell_score(0, 0.5, 0.6, 99), eligible=False)]) is None


class TestSelectByTheFilesRule:
    SAMPLE = [bet(i, ((i * 37) % 21 - 8) / 100) for i in range(60)]

    def select(self, **changes: object) -> cs.GridSelection:
        prereg = holdout.Preregistration.model_validate(preregistration(**changes))
        return cs.select_from(prereg, "0" * 64, [replay(0, (EPL_2024_26, self.SAMPLE))])

    def test_a_round_one_file_draws_with_seed_821_on_round_ones_blocks(self) -> None:
        selected = self.select()

        assert selected.rule == cs.ROUND_ONE
        assert [b.name for b in selected.blocks] == ["five leagues 2024-25"]
        assert selected.scores[0].lower_bound == pytest.approx(0.007, abs=1e-12)

    def test_a_round_two_file_draws_with_seed_975_on_its_pools_blocks(self) -> None:
        selected = self.select(
            selection_rule=ROUND_TWO_LINK, leagues=["basketball_nba"], market="h2h"
        )

        assert selected.rule == cs.ROUND_TWO
        assert [b.name for b in selected.blocks] == ["NBA 2020-23", "NBA 2023-25", "NBA 2026-27"]
        assert selected.scores[0].lower_bound == cs.lower_bound(self.SAMPLE, 975)
        assert cs.lower_bound(self.SAMPLE, 975) != cs.lower_bound(self.SAMPLE, 821)


class TestPowerDevigScore:
    def test_an_idea_betting_above_four_reports_the_power_mean_on_every_cell(self) -> None:
        replays = [
            replay(0, (EPL_2024_26, [bet(1, 0.1, price=4.5, power=0.02)])),
            replay(1, (EPL_2024_26, [bet(2, 0.1, power=0.04)])),
        ]

        selected = cs.select_from(
            holdout.Preregistration.model_validate(preregistration()), "0" * 64, replays
        )

        assert selected.longshots
        assert [s.power_mean_ev for s in selected.scores] == [
            pytest.approx(0.02),
            pytest.approx(0.04),
        ]

    def test_an_idea_betting_at_four_or_below_does_not(self) -> None:
        replays = [replay(0, (EPL_2024_26, [bet(1, 0.1, price=4.0, power=0.02)]))]

        selected = cs.select_from(
            holdout.Preregistration.model_validate(preregistration()), "0" * 64, replays
        )

        assert not selected.longshots and selected.scores[0].power_mean_ev is None

    def test_it_never_changes_the_pick(self) -> None:
        strong = [bet(i, 0.1, price=5.0, power=-0.2) for i in range(50)]
        weak = [bet(100 + i, 0.05, price=5.0, power=0.3) for i in range(50)]

        selected = cs.select_from(
            holdout.Preregistration.model_validate(preregistration()),
            "0" * 64,
            [replay(0, (EPL_2024_26, weak)), replay(1, (EPL_2024_26, strong))],
        )

        assert selected.picked is not None and selected.picked.index == 1


@pytest.fixture
def directory(tmp_path: Path) -> Path:
    """``candidates/`` with the grid file of issue 610's `1x2` version 1."""
    directory = tmp_path / "candidates"
    (directory / "preregistrations").mkdir(parents=True)
    write_grid(directory)
    return directory


def write_grid(directory: Path, **changes: object) -> Path:
    path = directory / "preregistrations" / f"{STEM}.yaml"
    path.write_text(yaml.safe_dump(preregistration(**changes)))
    return path


TODAY = date(2026, 11, 11)


class TestRefusals:
    def test_a_grid_file_links_to_a_rounds_rule(self, directory: Path) -> None:
        path = write_grid(
            directory, selection_rule="https://github.com/Acusick1/odds/issues/999#rule"
        )
        with pytest.raises(cs.SelectionRefused, match="no round's rule"):
            cs.load_selectable(path, directory, TODAY)

    def test_a_round_two_grid_file_is_selectable(self, directory: Path) -> None:
        path = write_grid(directory, selection_rule=ROUND_TWO_LINK)

        assert cs.load_selectable(path, directory, TODAY).selection_rule == ROUND_TWO_LINK

    def test_an_unregistered_rule_is_refused_by_name(self, directory: Path) -> None:
        path = write_grid(directory, rule="no_such_rule")
        with pytest.raises(cs.SelectionRefused, match="unknown rule 'no_such_rule'"):
            cs.load_selectable(path, directory, TODAY)

    def test_a_cell_the_rule_rejects_is_refused_before_any_replay(self, directory: Path) -> None:
        path = write_grid(directory, grid={**HOLDOUT_GRID, "nonsense": [1]})
        with pytest.raises(cs.SelectionRefused, match="nonsense"):
            cs.load_selectable(path, directory, TODAY)

    def test_an_existing_selection_is_never_replaced(self, directory: Path) -> None:
        (directory / "selections").mkdir()
        (directory / "selections" / f"{STEM}.yaml").write_text("{}\n")
        with pytest.raises(cs.SelectionRefused, match="never changed"):
            cs.load_selectable(directory / "preregistrations" / f"{STEM}.yaml", directory, TODAY)

    def test_a_file_outside_preregistrations_is_refused(
        self, directory: Path, tmp_path: Path
    ) -> None:
        elsewhere = tmp_path / f"{STEM}.yaml"
        elsewhere.write_text(yaml.safe_dump(preregistration()))
        with pytest.raises(cs.SelectionRefused, match="preregistrations"):
            cs.load_selectable(elsewhere, directory, TODAY)

    def test_a_file_named_for_another_identity_is_refused(self, directory: Path) -> None:
        path = directory / "preregistrations" / "611-1x2-v1.yaml"
        path.write_text(yaml.safe_dump(preregistration()))
        with pytest.raises(cs.SelectionRefused, match="must be named"):
            cs.load_selectable(path, directory, TODAY)


class TestCommand:
    @pytest.fixture
    def replays(self, monkeypatch: pytest.MonkeyPatch, directory: Path) -> list[cs.CellReplay]:
        """Stub the replay with the cells' bets, set by each test, and the session."""
        stubbed: list[cs.CellReplay] = []

        async def replay_cells(_session: object, prereg: holdout.Preregistration, _today: date):
            return stubbed

        session = AsyncMock()

        class Maker:
            async def __aenter__(self) -> Any:
                return session

            async def __aexit__(self, *_exc: object) -> None:
                return None

        monkeypatch.setattr(cs, "replay_cells", replay_cells)
        monkeypatch.setattr("odds_cli.commands.candidates.candidates_dir", lambda: directory)
        monkeypatch.setattr("odds_cli.commands.candidates.async_session_maker", Maker)
        return stubbed

    def cells(self) -> list[dict[str, object]]:
        return holdout.Preregistration.model_validate(preregistration()).candidate_cells()

    def invoke(self, directory: Path, *extra: str) -> Any:
        path = str(directory / "preregistrations" / f"{STEM}.yaml")
        return RUNNER.invoke(app, ["candidates", "select", path, *extra])

    def test_writes_the_picked_cell_as_a_selection_the_holdout_loads(
        self, directory: Path, replays: list[cs.CellReplay], tmp_path: Path
    ) -> None:
        cells = self.cells()
        replays += [
            replay(0, (FIVE_2024_25, [bet(i, 0.02) for i in range(60)]), cell=cells[0]),
            replay(1, (FIVE_2024_25, [bet(i, 0.05) for i in range(60)]), cell=cells[1]),
            replay(2, (FIVE_2024_25, [bet(i, 0.09) for i in range(10)]), cell=cells[2]),
            replay(3, (FIVE_2024_25, []), cell=cells[3]),
        ]
        out = tmp_path / "selection.json"

        result = self.invoke(directory, "--json", str(out))

        assert result.exit_code == 0, result.stdout
        assert "Picked cell 2" in result.stdout
        written = directory / "selections" / f"{STEM}.yaml"
        plan = holdout.load_plan(written, directory)
        assert plan.cell == cells[1]
        payload = json.loads(out.read_text())
        assert payload["picked"] == 1
        assert [c["eligible"] for c in payload["cells"]] == [True, True, False, False]
        placed = payload["cells"][1]["placed"][0]
        assert placed["block"] == "five leagues 2024-25"
        assert placed["ev"] == pytest.approx(0.05)
        assert set(placed) == {
            "block",
            "event_id",
            "league",
            "kickoff",
            "decision_time",
            "outcome",
            "line",
            "bookmaker",
            "price",
            "p_close",
            "ev",
            "close_source",
            "estimated_ev",
        }
        assert placed["close_source"] == "betfair"
        assert payload["cells"][1]["closes"] == {"betfair": 60}
        assert "betfair 60" in result.stdout

    def test_no_eligible_cell_kills_the_idea_and_writes_nothing(
        self, directory: Path, replays: list[cs.CellReplay]
    ) -> None:
        replays += [
            replay(i, (FIVE_2024_25, [bet(j, -0.01) for j in range(60)]), cell=cell)
            for i, cell in enumerate(self.cells())
        ]

        result = self.invoke(directory)

        assert result.exit_code == 0, result.stdout
        assert "killed on development data" in result.stdout
        assert not (directory / "selections").exists()

    def test_a_refusal_exits_one_without_replaying(
        self, directory: Path, replays: list[cs.CellReplay]
    ) -> None:
        write_grid(directory, rule="no_such_rule")

        result = self.invoke(directory)

        assert result.exit_code == 1 and "unknown rule 'no_such_rule'" in result.stdout

    @pytest.fixture
    def stored(self, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        records: list[Any] = []

        async def store(_session: object, found: list[Any]) -> None:
            records.extend(found)

        monkeypatch.setattr("odds_analytics.backtest_store.store_runs", store)
        monkeypatch.setattr("odds_cli.commands.candidates.current_git_sha", lambda: "d" * 40)
        return records

    def grid(self, replays: list[cs.CellReplay], *evs: float, n: int = 60) -> None:
        cells = self.cells()
        replays += [
            replay(i, (FIVE_2024_25, [bet(j, ev) for j in range(n)]), cell=cells[i])
            for i, ev in enumerate(evs)
        ]

    def test_stores_every_cell_with_the_picked_cells_bets_and_writes_the_selection(
        self, directory: Path, replays: list[cs.CellReplay], stored: list[Any]
    ) -> None:
        self.grid(replays, 0.02, 0.05, 0.03, 0.01)

        result = self.invoke(directory, "--store")

        assert result.exit_code == 0, result.stdout
        assert (directory / "selections" / f"{STEM}.yaml").exists()
        assert [(r.run.cell_index, r.run.selected, len(r.bets)) for r in stored] == [
            (0, False, 0),
            (1, True, 60),
            (2, False, 0),
            (3, False, 0),
        ]
        assert {r.run.git_sha for r in stored} == {"d" * 40}
        assert "Stored development run" in result.stdout

    def test_without_the_flag_nothing_is_stored(
        self, directory: Path, replays: list[cs.CellReplay], stored: list[Any]
    ) -> None:
        self.grid(replays, 0.02, 0.05, 0.03, 0.01)

        assert self.invoke(directory).exit_code == 0
        assert stored == []

    def test_a_killed_idea_stores_its_cells_with_none_selected(
        self, directory: Path, replays: list[cs.CellReplay], stored: list[Any]
    ) -> None:
        self.grid(replays, -0.01, -0.02, -0.03, -0.01)

        result = self.invoke(directory, "--store")

        assert result.exit_code == 0, result.stdout
        assert [r.run.selected for r in stored] == [False] * 4
        assert not (directory / "selections").exists()

    def test_a_selection_that_exists_is_replayed_and_checked_not_rewritten(
        self, directory: Path, replays: list[cs.CellReplay], stored: list[Any]
    ) -> None:
        self.grid(replays, 0.02, 0.05, 0.03, 0.01)
        assert self.invoke(directory).exit_code == 0
        written = directory / "selections" / f"{STEM}.yaml"
        before = written.read_text()

        result = self.invoke(directory, "--store")

        assert result.exit_code == 0, result.stdout
        assert written.read_text() == before
        assert "the recorded selection" in result.stdout
        assert [r.run.selected for r in stored] == [False, True, False, False]

    def test_a_replay_that_picks_another_cell_than_the_recorded_one_stores_nothing(
        self, directory: Path, replays: list[cs.CellReplay], stored: list[Any]
    ) -> None:
        self.grid(replays, 0.02, 0.05, 0.03, 0.01)
        assert self.invoke(directory).exit_code == 0
        replays.clear()
        self.grid(replays, 0.02, 0.01, 0.06, 0.01)

        result = self.invoke(directory, "--store")

        assert result.exit_code == 1 and "no longer picks the recorded cell" in result.stdout
        assert stored == []

    def test_an_existing_selection_is_still_refused_without_the_flag(
        self, directory: Path, replays: list[cs.CellReplay], stored: list[Any]
    ) -> None:
        self.grid(replays, 0.02, 0.05, 0.03, 0.01)
        assert self.invoke(directory).exit_code == 0

        result = self.invoke(directory)

        assert result.exit_code == 1 and "never changed" in result.stdout
