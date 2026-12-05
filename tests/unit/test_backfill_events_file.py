"""`odds backfill --events-file` reads event ids from a file."""

from pathlib import Path

import pytest
import typer
from odds_cli.commands.backfill import _read_event_ids

PROMOTED_CLUBS = Path(__file__).parents[2] / "backfills/proposed/promoted-club-events-2026-27.txt"


class TestReadEventIds:
    def test_no_file_means_no_restriction(self) -> None:
        assert _read_event_ids(None) is None

    def test_reads_ids_ignoring_blank_lines_and_comments(self, tmp_path: Path) -> None:
        path = tmp_path / "ids.txt"
        path.write_text("# La Liga\n29407\n\n29417  # second\n")

        assert _read_event_ids(str(path)) == {29407, 29417}

    @pytest.mark.parametrize("content", ["", "# only a comment\n", "abc\n"])
    def test_an_empty_or_malformed_file_is_a_usage_error(
        self, tmp_path: Path, content: str
    ) -> None:
        path = tmp_path / "ids.txt"
        path.write_text(content)

        with pytest.raises(typer.Exit):
            _read_event_ids(str(path))

    def test_reads_the_committed_promoted_club_file(self) -> None:
        assert len(_read_event_ids(str(PROMOTED_CLUBS)) or ()) == 29
