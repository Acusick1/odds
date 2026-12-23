"""The replication blocks, the draft each block replays and the replicate command."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
import yaml
from odds_analytics import cell_selection, holdout, replication
from odds_cli.main import app
from odds_core.candidates import RuleCandidate
from odds_lambda.candidate_rules.pinning import rule_sha256
from typer.testing import CliRunner

from tests.unit.test_cell_selection import bet

RUNNER = CliRunner(env={"COLUMNS": "250"})
SIX_LEAGUES = ["soccer_epl", *holdout.FIVE_LEAGUES]
BLOCKS = {b.name: b for b in replication.REPLICATION_BLOCKS}


def candidate() -> RuleCandidate:
    return RuleCandidate.model_validate(
        {
            "name": "gap",
            "description": "d",
            "kind": "rule",
            "books": "uk_retail",
            "market": "1x2",
            "leagues": SIX_LEAGUES,
            "version": 1,
            "issue": 842,
            "start_date": "2026-01-01",
            "status": "active",
            "rule": "exchange_gap",
            "rule_sha256": rule_sha256("exchange_gap"),
            "params": {
                "threshold": 0.03,
                "minutes_before_kickoff": [360],
                "max_input_age_minutes": 10,
            },
        }
    )


class TestBlocks:
    @pytest.mark.parametrize("block", replication.REPLICATION_BLOCKS, ids=lambda b: b.name)
    def test_no_block_reaches_a_round_one_development_block_or_the_seal(
        self, block: cell_selection.Block
    ) -> None:
        for league, ranges in block.days().items():
            for start, end in ranges:
                assert not holdout.intersecting(league, start, end)
                for dev in cell_selection.ROUND_ONE.blocks:
                    for dev_start, dev_end in dev.days().get(league, []):
                        assert end < dev_start or start > dev_end

    def test_the_2021_23_block_leaves_out_the_leagues_issue_969_failed(self) -> None:
        twelve = BLOCKS["twelve leagues 2021-23"]
        assert set(twelve.leagues).isdisjoint(replication.CLOSE_CHECK_FAILED)
        assert set(twelve.leagues).isdisjoint(replication.CLOSE_CHECK_UNTESTABLE)
        assert len(twelve.leagues) == 8

    def test_the_league_issue_969_could_not_test_has_its_own_2021_23_block(self) -> None:
        greek = BLOCKS["Greek Super League 2021-23, close untested"]
        assert greek.leagues == replication.CLOSE_CHECK_UNTESTABLE
        assert greek.days() == {
            league: [(date(2021, 8, 1), date(2023, 7, 31))]
            for league in replication.CLOSE_CHECK_UNTESTABLE
        }


class TestBlockDraft:
    def test_adds_the_block_leagues_after_the_candidates_own(self) -> None:
        block = BLOCKS["twelve leagues 2023-25"]
        draft = replication.block_draft(candidate(), block)
        assert draft.leagues == [*SIX_LEAGUES, *block.leagues]

    def test_leaves_a_block_of_its_own_leagues_as_registered(self) -> None:
        draft = replication.block_draft(candidate(), BLOCKS["five leagues 2022-24"])
        assert draft.leagues == SIX_LEAGUES


class TestScore:
    def test_scores_only_bets_with_a_close(self) -> None:
        s = replication.score([bet(1, 0.1), bet(1, 0.3), bet(2, None)])
        assert (s.placed, s.bets, s.events) == (3, 2, 1)
        assert s.mean_ev == pytest.approx(0.2)
        assert s.interval == (pytest.approx(0.2), pytest.approx(0.2))


class TestCommand:
    def test_prints_each_block_and_writes_the_bets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        path = tmp_path / "gap.yaml"
        path.write_text(yaml.safe_dump(candidate().model_dump(mode="json")))
        blocks = replication.REPLICATION_BLOCKS

        async def replicate(_session: object, c: RuleCandidate) -> replication.Replication:
            placed = ((blocks[0], (bet(1, 0.05), bet(2, None))),) + tuple(
                (b, ()) for b in blocks[1:]
            )
            return replication.Replication(
                c,
                tuple(
                    replication.BlockReplication(b, bets, replication.score(bets))
                    for b, bets in placed
                ),
            )

        class Maker:
            async def __aenter__(self) -> Any:
                return AsyncMock()

            async def __aexit__(self, *_exc: object) -> None:
                return None

        monkeypatch.setattr(replication, "replicate", replicate)
        monkeypatch.setattr("odds_cli.commands.candidates.async_session_maker", Maker)
        out = tmp_path / "out.json"

        result = RUNNER.invoke(app, ["candidates", "replicate", str(path), "--json", str(out)])

        assert result.exit_code == 0, result.stdout
        assert "#842 gap v1" in result.stdout
        assert "twelve leagues 2023-25" in result.stdout
        payload = json.loads(out.read_text())
        assert payload[0]["candidate"]["issue"] == 842
        assert payload[0]["blocks"][0]["name"] == "EPL 2021-22"
        assert payload[0]["blocks"][0]["score"]["bets"] == 1
        assert [p["block"] for p in payload[0]["placed"]] == ["EPL 2021-22"] * 2
