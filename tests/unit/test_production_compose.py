"""docker-compose.production.yml, the Postgres definition only the production host selects."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def postgres(compose_file: str) -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / compose_file).read_text())["services"]["postgres"]


class TestProductionCompose:
    def test_the_command_starts_with_every_shared_setting(self) -> None:
        shared = postgres("docker-compose.yml")["command"]

        assert postgres("docker-compose.production.yml")["command"][: len(shared)] == shared

    def test_the_image_tag_is_the_digest_of_the_files_it_is_built_from(self) -> None:
        directory = REPO_ROOT / "deployment/postgres"
        listing = "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
            for path in sorted(directory.iterdir())
        )
        digest = hashlib.sha256(listing.encode()).hexdigest()[:12]

        assert postgres("docker-compose.production.yml")["image"] == f"odds-postgres:{digest}"

    def test_postgres_is_not_the_init_process(self) -> None:
        # As PID 1 it adopts pgBackRest's detached archiver, whose failure then restarts Postgres.
        assert postgres("docker-compose.production.yml")["init"] is True

    @pytest.mark.parametrize(
        "ports",
        [
            postgres("docker-compose.yml")["ports"],
            # Compose adds these to the shared ones.
            postgres("docker-compose.production.yml").get("ports", []),
        ],
        ids=["shared", "production"],
    )
    def test_postgres_is_published_on_loopback_only(self, ports: list[str]) -> None:
        assert all(port.startswith("127.0.0.1:") for port in ports)

    def test_only_production_archives(self) -> None:
        shared = postgres("docker-compose.yml")

        assert "build" not in shared
        assert not any("archive" in argument for argument in shared["command"])
