"""deployment/collector/usage.sh against stand-in sar and aws commands and a directory as S3."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

USAGE = Path(__file__).resolve().parents[2] / "deployment" / "collector" / "usage.sh"

SAR = """#!/usr/bin/env bash
grep -q damaged "${*: -1}" && exit 1
cat "${*: -1}"
"""
AWS = r"""#!/usr/bin/env bash
[[ "$1" == sts ]] && { echo 123456789012; exit; }
[[ "${FAIL:-}" == upload ]] && exit 1
to="${*: -1}"
mkdir -p "$S3/$(dirname "${to#s3://}")"
cp "${*: -2:1}" "$S3/${to#s3://}"
"""


@pytest.fixture
def host(tmp_path: Path) -> Path:
    for directory in ("bin", "sa"):
        (tmp_path / directory).mkdir()
    for name, body in (("sar", SAR), ("aws", AWS)):
        (tmp_path / "bin" / name).write_text(body)
        (tmp_path / "bin" / name).chmod(0o755)
    return tmp_path


def sample(host: Path, name: str, modified: int, content: str | None = None) -> None:
    path = host / "sa" / name
    path.write_text(f"{content or name}\n")
    os.utime(path, (modified, modified))


def store_usage(host: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(USAGE)],
        env={
            "PATH": f"{host / 'bin'}:/usr/bin:/bin",
            "S3": str(host / "s3"),
            "ODDS_COLLECTOR_SA_DIR": str(host / "sa"),
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


class TestUsage:
    def test_every_day_is_stored_oldest_first_across_a_month_end(self, host: Path) -> None:
        sample(host, "sa01", 200)
        sample(host, "sa31", 100)
        sample(host, "sar31", 150)

        result = store_usage(host)

        assert result.returncode == 0, result.stderr
        [stored] = (host / "s3" / "odds-collector-dumps-123456789012" / "usage").iterdir()
        assert stored.read_text() == "sa31\nsa01\n"
        assert stored.name in result.stdout

    def test_no_history_is_a_failure(self, host: Path) -> None:
        assert store_usage(host).returncode != 0

    def test_a_damaged_day_does_not_lose_the_others(self, host: Path) -> None:
        sample(host, "sa01", 100)
        sample(host, "sa02", 200, "damaged")
        sample(host, "sa03", 300)

        result = store_usage(host)

        assert result.returncode == 0, result.stderr
        [stored] = (host / "s3" / "odds-collector-dumps-123456789012" / "usage").iterdir()
        assert stored.read_text() == "sa01\nsa03\n"
        assert "sa02" in result.stderr

    @pytest.mark.parametrize(("content", "failure"), [("damaged", ""), ("good", "upload")])
    def test_a_failure_reports_nothing_stored(self, host: Path, content: str, failure: str) -> None:
        sample(host, "sa01", 100, content)

        result = store_usage(host, FAIL=failure)

        assert result.returncode != 0
        assert "Usage history" not in result.stdout
