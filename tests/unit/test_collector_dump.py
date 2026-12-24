"""deployment/collector/dump.sh against stand-in docker and aws commands and a directory as S3."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

DUMP = Path(__file__).resolve().parents[2] / "deployment" / "collector" / "dump.sh"

DOCKER = r"""#!/usr/bin/env bash
[[ -n "${FAIL:-}" && "$*" == *"$FAIL"* ]] && exit 1
case "$*" in
*pg_isready*) exit 0 ;;
*psql*) echo abc123 ;;
*pg_dump*) echo "archive" ;;
*pg_restore*) [[ "$(cat)" == archive ]] ;;
esac
"""
AWS = r"""#!/usr/bin/env bash
[[ "$1" == sts ]] && { echo 123456789012; exit; }
from="${*: -2:1}"; to="${*: -1}"
if [[ "$to" == s3://* ]]; then
    [[ "${FAIL:-}" == upload ]] && exit 1
    mkdir -p "$S3/$(dirname "${to#s3://}")"
    cp "$from" "$S3/${to#s3://}"
    [[ "${FAIL:-}" == corrupt ]] && echo damage >>"$S3/${to#s3://}"
    exit 0
fi
cp "$S3/${from#s3://}" "$to"
"""


@pytest.fixture
def host(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("docker", DOCKER), ("aws", AWS)):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return tmp_path


def dump(host: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(DUMP), "hourly"],
        env={
            "PATH": f"{host / 'bin'}:/usr/bin:/bin",
            "S3": str(host / "s3"),
            "ODDS_COLLECTOR_STATE": str(host / "state"),
            "COLLECTOR_LOCKED": "1",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


class TestDump:
    def test_a_good_dump_is_stored_and_recorded_under_its_schema(self, host: Path) -> None:
        result = dump(host)

        assert result.returncode == 0, result.stderr
        key = result.stdout.strip().removeprefix("DUMP_KEY=")
        assert key.startswith("dumps/") and key.endswith("-hourly-abc123.dump")
        assert (host / "s3" / "odds-collector-dumps-123456789012" / key).read_text() == "archive\n"
        assert (host / "state" / "last-dump").read_text().strip() == key

    @pytest.mark.parametrize("failure", ["psql", "pg_dump", "pg_restore", "upload", "corrupt"])
    def test_a_failure_exits_non_zero_and_keeps_the_last_good_dump_on_record(
        self, host: Path, failure: str
    ) -> None:
        dump(host)
        (host / "state" / "last-dump").write_text("earlier")

        result = dump(host, FAIL=failure)

        assert result.returncode != 0
        assert "DUMP_KEY" not in result.stdout
        assert (host / "state" / "last-dump").read_text() == "earlier"
