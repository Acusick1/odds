"""Unit tests for configuration management."""

import os
import re
from collections.abc import Mapping
from operator import attrgetter
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import pytest

# Set up minimal environment before importing Settings
if "ODDS_API_KEY" not in os.environ:
    os.environ["ODDS_API_KEY"] = "test_key"
if "DATABASE_URL" not in os.environ:
    os.environ["DATABASE_URL"] = "postgresql://test:test@localhost/test"

from odds_core.config import APIConfig, Settings
from pydantic import BaseModel, ValidationError

DATABASE_URL = "postgresql://test:test@localhost/test"

# A value for every section, each differing from its default.
POLLUTED_ENV_FILE = (
    "DISCORD_WEBHOOK_URL=https://discord.example/hook\n"
    "ALERT_ENABLED=true\n"
    "ODDS_API_KEYS=leaked-a,leaked-b\n"
    "DATABASE_POOL_SIZE=50\n"
    "AGENT_DATABASE_URL=postgresql://agent/db\n"
    'SPORTS=["soccer_epl"]\n'
    "SCHEDULER_DRY_RUN=true\n"
    "AWS_REGION=eu-west-2\n"
    "ENABLE_VALIDATION=false\n"
    "LOG_LEVEL=DEBUG\n"
    "POLYMARKET_ENABLED=false\n"
    "BETFAIR_LOOKAHEAD_HOURS=1\n"
    "BACKUP_REMOTE=r2:leaked\n"
    "AGENT_MODEL=leaked-model\n"
)


@pytest.fixture
def polluted_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run from a directory whose `.env` sets a value in every section."""
    env_file = tmp_path / ".env"
    env_file.write_text(POLLUTED_ENV_FILE)
    monkeypatch.chdir(tmp_path)
    return env_file


class TestSettings:
    """Tests for Settings configuration."""

    @pytest.mark.usefixtures("polluted_env_file")
    def test_settings_defaults(self) -> None:
        """A `.env` that sets alert values leaves a cleared, file-less load at defaults."""
        with patch.dict(
            os.environ, {"ODDS_API_KEY": "test_key", "DATABASE_URL": DATABASE_URL}, clear=True
        ):
            settings = Settings(_env_file=None)

            assert settings.api.base_url == "https://api.the-odds-api.com/v4"
            assert settings.api.keys is None
            assert settings.database.pool_size == 5
            assert settings.data_collection.sports == [
                "soccer_epl",
                "baseball_mlb",
                "basketball_nba",
            ]
            assert settings.data_collection.bookmakers_for("soccer_epl") == [
                "pinnacle",
                "betfair_ex_uk",
                "williamhill",
                "paddypower",
                "skybet",
                "ladbrokes_uk",
                "coral",
                "betfred_uk",
                "betvictor",
                "sport888",
            ]
            assert settings.data_collection.markets == ["h2h", "spreads", "totals"]
            assert settings.data_collection.regions == ["us"]
            assert settings.scheduler.backend == "local"
            assert settings.scheduler.dry_run is False
            assert settings.scheduler.lookahead_days == 7
            assert settings.scheduler.bootstrap_jobs == [
                # "agent-run",
                "fetch-odds",
                "fetch-scores",
                "update-status",
                "check-health",
                "fetch-oddsportal",
                "fetch-oddsportal-results",
                "fetch-mlb-results",
                "fetch-espn-games",
                "fetch-betfair-exchange",
                "fetch-polymarket-odds",
                "fetch-mlb-probables",
                "fetch-injuries",
                "run-candidates",
                "backup-database",
            ]
            assert settings.data_quality.enable_validation is True
            assert settings.alerts.alert_enabled is False
            assert settings.alerts.discord_webhook_url is None
            assert settings.logging.level == "INFO"

    def test_settings_custom_values(self):
        """Test custom configuration values."""
        with patch.dict(
            os.environ,
            {
                "ODDS_API_KEY": "custom_key",
                "DATABASE_URL": "postgresql://custom",
                "SCHEDULER_BACKEND": "aws",
                "SCHEDULER_DRY_RUN": "true",
                "SCHEDULER_LOOKAHEAD_DAYS": "14",
                "ENABLE_VALIDATION": "false",
                "LOG_LEVEL": "DEBUG",
            },
        ):
            settings = Settings()

            assert settings.api.key == "custom_key"
            assert settings.database.url == "postgresql://custom"
            assert settings.scheduler.backend == "aws"
            assert settings.scheduler.dry_run is True
            assert settings.scheduler.lookahead_days == 14
            assert settings.data_quality.enable_validation is False
            assert settings.logging.level == "DEBUG"

    def test_settings_bookmakers(self):
        """Test bookmaker configuration."""
        with patch.dict(
            os.environ,
            {"ODDS_API_KEY": "test_key", "DATABASE_URL": "postgresql://test:test@localhost/test"},
        ):
            settings = Settings()

            expected_bookmakers = [
                "pinnacle",
                "circasports",
                "draftkings",
                "fanduel",
                "betmgm",
                "williamhill_us",
                "betrivers",
                "bovada",
            ]

            assert settings.data_collection.bookmakers_for("baseball_mlb") == expected_bookmakers
            assert settings.data_collection.bookmakers_for("basketball_nba") == [
                "pinnacle",
                "williamhill",
                "ladbrokes_uk",
                "coral",
                "sport888",
                "betvictor",
                "paddypower",
                "skybet",
                "unibet_uk",
                "betway",
            ]

    def test_settings_bookmakers_fit_one_region(self):
        """Each sport names at most 10 bookmakers, which the Odds API bills as one region."""
        with patch.dict(
            os.environ,
            {"ODDS_API_KEY": "test_key", "DATABASE_URL": "postgresql://test:test@localhost/test"},
            clear=True,
        ):
            settings = Settings(_env_file=None)

            for bookmakers in settings.data_collection.bookmakers.values():
                assert len(bookmakers) <= 10

    def test_settings_bookmakers_unknown_sport_raises(self):
        """A sport with no configured bookmakers fails instead of requesting none."""
        with patch.dict(
            os.environ,
            {"ODDS_API_KEY": "test_key", "DATABASE_URL": "postgresql://test:test@localhost/test"},
            clear=True,
        ):
            settings = Settings(_env_file=None)

            with pytest.raises(ValueError, match="icehockey_nhl"):
                settings.data_collection.bookmakers_for("icehockey_nhl")

    def test_settings_aws_configuration(self):
        """Test AWS-specific configuration fields."""
        with patch.dict(
            os.environ,
            {
                "ODDS_API_KEY": "test_key",
                "DATABASE_URL": "postgresql://test:test@localhost/test",
                "SCHEDULER_BACKEND": "aws",
                "AWS_REGION": "us-east-1",
                "AWS_LAMBDA_ARN": "arn:aws:lambda:us-east-1:123456789:function:fetch-odds",
            },
        ):
            settings = Settings()

            assert settings.scheduler.backend == "aws"
            assert settings.aws.region == "us-east-1"
            assert (
                settings.aws.lambda_arn == "arn:aws:lambda:us-east-1:123456789:function:fetch-odds"
            )

    def test_polymarket_defaults(self):
        """Test Polymarket configuration defaults."""
        with patch.dict(
            os.environ,
            {"ODDS_API_KEY": "test_key", "DATABASE_URL": "postgresql://test:test@localhost/test"},
            clear=True,
        ):
            settings = Settings(_env_file=None)

            assert settings.polymarket.gamma_base_url == "https://gamma-api.polymarket.com"
            assert settings.polymarket.clob_base_url == "https://clob.polymarket.com"
            assert settings.polymarket.enabled is True

    def test_polymarket_env_overrides(self):
        """Test Polymarket configuration from environment variables."""
        with patch.dict(
            os.environ,
            {
                "ODDS_API_KEY": "test_key",
                "DATABASE_URL": "postgresql://test:test@localhost/test",
                "POLYMARKET_ENABLED": "false",
            },
        ):
            settings = Settings()

            assert settings.polymarket.enabled is False

    def test_betfair_defaults(self):
        """Defaults: disabled, no creds."""
        with patch.dict(os.environ, {"DATABASE_URL": DATABASE_URL}, clear=True):
            cfg = Settings(_env_file=None).betfair
        assert cfg.enabled is False
        assert cfg.username is None
        assert cfg.password is None
        assert cfg.app_key is None
        assert cfg.cert_file is None
        assert cfg.cert_key is None
        assert cfg.lookahead_hours == 168

    def test_betfair_enabled_requires_credentials(self):
        """enabled=True with missing creds must fail at config load, not at runtime."""
        with patch.dict(
            os.environ,
            {"DATABASE_URL": DATABASE_URL, "BETFAIR_ENABLED": "true", "BETFAIR_APP_KEY": "k"},
            clear=True,
        ):
            with pytest.raises(ValidationError) as exc_info:
                Settings(_env_file=None)
        msg = str(exc_info.value)
        assert "BETFAIR_USERNAME" in msg
        assert "BETFAIR_PASSWORD" in msg

    def test_betfair_disabled_skips_credential_check(self):
        """enabled=False with no creds is valid (default state)."""
        with patch.dict(
            os.environ, {"DATABASE_URL": DATABASE_URL, "BETFAIR_ENABLED": "false"}, clear=True
        ):
            assert Settings(_env_file=None).betfair.enabled is False


class TestAPIConfigKeys:
    def test_keys_alone_satisfy_config(self):
        with patch.dict(
            os.environ,
            {"ODDS_API_KEYS": "a,b", "DATABASE_URL": "postgresql://test:test@localhost/test"},
            clear=True,
        ):
            settings = Settings(_env_file=None)

        assert settings.api.key is None
        assert settings.api.keys == "a,b"

    def test_each_sport_spends_the_key_at_its_index(self):
        api = APIConfig(keys="epl-key, nba-key")

        assert api.key_for("soccer_epl") == "epl-key"
        assert api.key_for(None) == "epl-key"
        assert api.key_for("basketball_nba") == "nba-key"

    def test_single_key_serves_the_sports_at_index_zero(self):
        api = APIConfig(key="only")

        assert api.key_for("soccer_epl") == "only"

    def test_a_sport_beyond_the_configured_keys_raises(self):
        api = APIConfig(key="only")

        with pytest.raises(ValueError, match="basketball_nba spends Odds API key index 1"):
            api.key_for("basketball_nba")

    def test_key_index_comes_from_the_environment(self):
        with patch.dict(
            os.environ,
            {
                "DATABASE_URL": DATABASE_URL,
                "ODDS_API_KEYS": "a,b",
                "ODDS_API_KEY_INDEX_BY_SPORT": '{"baseball_mlb": 1}',
            },
            clear=True,
        ):
            api = Settings(_env_file=None).api

        assert api.key_for("baseball_mlb") == "b"
        assert api.key_for("basketball_nba") == "a"

    def test_acquisition_key_is_the_one_at_its_index_whatever_the_sport(self):
        api = APIConfig(keys="a,b,c", acquisition_key_index=2)

        assert api.acquisition_key() == "c"
        assert api.key_for("basketball_nba") == "b"

    def test_an_unset_acquisition_key_index_raises_rather_than_using_key_zero(self):
        api = APIConfig(keys="a,b")

        with pytest.raises(ValueError, match="ODDS_API_ACQUISITION_KEY_INDEX"):
            api.acquisition_key()

    def test_an_acquisition_index_beyond_the_configured_keys_raises(self):
        api = APIConfig(key="only", acquisition_key_index=1)

        with pytest.raises(ValueError, match="backfill spends Odds API key index 1"):
            api.acquisition_key()


class TestEnvExampleTemplate:
    """`.env.example` copied to `.env` loads, with its commented settings enabled or not."""

    TEMPLATE = Path(__file__).resolve().parents[2] / ".env.example"

    @staticmethod
    def _load(env_text: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
        (tmp_path / ".env").write_text(env_text)
        monkeypatch.chdir(tmp_path)
        with patch.dict(os.environ, {}, clear=True):
            return Settings()

    def test_template_loads(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        settings = self._load(self.TEMPLATE.read_text(), tmp_path, monkeypatch)

        assert (
            settings.database.local_url
            == "postgresql+asyncpg://postgres:postgres@localhost:5433/odds"
        )

    def test_template_loads_with_commented_settings_enabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        enabled = re.sub(r"(?m)^# ([A-Z][A-Z0-9_]*=)", r"\1", self.TEMPLATE.read_text())

        settings = self._load(enabled, tmp_path, monkeypatch)

        assert settings.data_collection.sports == ["soccer_epl", "baseball_mlb", "basketball_nba"]
        assert settings.data_collection.markets == ["h2h", "spreads", "totals"]
        assert settings.data_collection.regions == ["us"]
        assert "fetch-oddsportal" in settings.scheduler.bootstrap_jobs
        assert settings.database.agent_url is not None
        assert settings.database.web_url is not None


class TestDatabaseURLsFromEnvFile:
    def test_auxiliary_urls_are_read_from_env_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".env").write_text(
            "DATABASE_URL=postgresql://main/db\n"
            "AGENT_DATABASE_URL=postgresql://agent/db\n"
            "WEB_DATABASE_URL=postgresql://web/db\n"
            "PROD_DATABASE_URL=postgresql://prod/db\n"
            "LOCAL_DATABASE_URL=postgresql://local/db\n"
        )
        monkeypatch.chdir(tmp_path)

        with patch.dict(os.environ, {}, clear=True):
            database = Settings().database

        assert database.url == "postgresql://main/db"
        assert database.agent_url == "postgresql://agent/db"
        assert database.web_url == "postgresql://web/db"
        assert database.prod_url == "postgresql://prod/db"
        assert database.local_url == "postgresql://local/db"

    def test_auxiliary_urls_default_to_none(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": "postgresql://main/db"}, clear=True):
            database = Settings(_env_file=None).database

        assert database.agent_url is None
        assert database.web_url is None
        assert database.prod_url is None
        assert database.local_url is None


BETFAIR_CREDENTIALS = {
    "BETFAIR_USERNAME": "alice",
    "BETFAIR_PASSWORD": "secret",
    "BETFAIR_APP_KEY": "appkey123",
}


class EnvCase(NamedTuple):
    env_name: str
    path: str
    raw: str
    expected: object
    alongside: Mapping[str, str] = {}


ENV_VAR_MAPPING: list[EnvCase] = [
    EnvCase("PROJECT_ROOT", "project_root", "/srv/odds", Path("/srv/odds")),
    EnvCase("ODDS_API_KEY", "api.key", "k1", "k1"),
    EnvCase("ODDS_API_KEYS", "api.keys", "a,b", "a,b"),
    EnvCase(
        "ODDS_API_KEY_INDEX_BY_SPORT",
        "api.key_index_by_sport",
        '{"soccer_epl": 2}',
        {"soccer_epl": 2},
    ),
    EnvCase("ODDS_API_ACQUISITION_KEY_INDEX", "api.acquisition_key_index", "2", 2),
    EnvCase("ODDS_API_BASE_URL", "api.base_url", "https://odds.example", "https://odds.example"),
    EnvCase("DATABASE_URL", "database.url", "postgresql://main/db", "postgresql://main/db"),
    EnvCase("DATABASE_POOL_SIZE", "database.pool_size", "9", 9),
    EnvCase(
        "AGENT_DATABASE_URL", "database.agent_url", "postgresql://agent/db", "postgresql://agent/db"
    ),
    EnvCase("WEB_DATABASE_URL", "database.web_url", "postgresql://web/db", "postgresql://web/db"),
    EnvCase(
        "PROD_DATABASE_URL", "database.prod_url", "postgresql://prod/db", "postgresql://prod/db"
    ),
    EnvCase(
        "LOCAL_DATABASE_URL", "database.local_url", "postgresql://local/db", "postgresql://local/db"
    ),
    EnvCase("SPORTS", "data_collection.sports", '["soccer_epl"]', ["soccer_epl"]),
    EnvCase(
        "BOOKMAKERS",
        "data_collection.bookmakers",
        '{"soccer_epl": ["pinnacle"]}',
        {"soccer_epl": ["pinnacle"]},
    ),
    EnvCase("MARKETS", "data_collection.markets", '["1x2"]', ["1x2"]),
    EnvCase("REGIONS", "data_collection.regions", '["uk"]', ["uk"]),
    EnvCase("SCHEDULER_BACKEND", "scheduler.backend", "aws", "aws"),
    EnvCase("SCHEDULER_DRY_RUN", "scheduler.dry_run", "true", True),
    EnvCase("SCHEDULER_LOOKAHEAD_DAYS", "scheduler.lookahead_days", "14", 14),
    EnvCase(
        "SCHEDULER_BOOTSTRAP_JOBS", "scheduler.bootstrap_jobs", '["check-health"]', ["check-health"]
    ),
    EnvCase("AWS_REGION", "aws.region", "us-east-1", "us-east-1"),
    EnvCase("AWS_LAMBDA_ARN", "aws.lambda_arn", "arn:aws:lambda:x", "arn:aws:lambda:x"),
    EnvCase("AWS_RULE_PREFIX", "aws.rule_prefix", "odds", "odds"),
    EnvCase("ENABLE_VALIDATION", "data_quality.enable_validation", "false", False),
    EnvCase("DISCORD_WEBHOOK_URL", "alerts.discord_webhook_url", "https://hook", "https://hook"),
    EnvCase("ALERT_ENABLED", "alerts.alert_enabled", "true", True),
    EnvCase("DEAD_MANS_SWITCH_URL", "alerts.dead_mans_switch_url", "https://ping", "https://ping"),
    EnvCase("QUOTA_WARNING_THRESHOLD", "alerts.quota_warning_threshold", "0.3", 0.3),
    EnvCase("QUOTA_CRITICAL_THRESHOLD", "alerts.quota_critical_threshold", "0.05", 0.05),
    EnvCase("STALE_DATA_HOURS", "alerts.stale_data_hours", "5", 5),
    EnvCase("STALE_CADENCE_MULTIPLIER", "alerts.stale_cadence_multiplier", "4.5", 4.5),
    EnvCase("STALE_LAST_INTERVAL_MULTIPLIER", "alerts.stale_last_interval_multiplier", "2.5", 2.5),
    EnvCase("STALE_REMINDER_MINUTES", "alerts.stale_reminder_minutes", "60", 60),
    EnvCase("BETFAIR_CLOSE_LOOKBACK_HOURS", "alerts.betfair_close_lookback_hours", "12", 12),
    EnvCase("DATA_QUALITY_ERROR_THRESHOLD", "alerts.data_quality_error_threshold", "3", 3),
    EnvCase(
        "HEARTBEAT_EXPECTATIONS",
        "alerts.heartbeat_expectations",
        '{"fetch-odds-epl": 4}',
        {"fetch-odds-epl": 4.0},
    ),
    EnvCase("HEARTBEAT_RETENTION_DAYS", "alerts.heartbeat_retention_days", "30", 30),
    EnvCase("LOG_LEVEL", "logging.level", "DEBUG", "DEBUG"),
    EnvCase("LOG_FILE", "logging.file", "/tmp/odds.log", "/tmp/odds.log"),
    EnvCase("POLYMARKET_GAMMA_BASE_URL", "polymarket.gamma_base_url", "https://g", "https://g"),
    EnvCase("POLYMARKET_CLOB_BASE_URL", "polymarket.clob_base_url", "https://c", "https://c"),
    EnvCase("POLYMARKET_ENABLED", "polymarket.enabled", "false", False),
    EnvCase("BETFAIR_ENABLED", "betfair.enabled", "true", True, BETFAIR_CREDENTIALS),
    EnvCase("BETFAIR_USERNAME", "betfair.username", "alice", "alice"),
    EnvCase("BETFAIR_PASSWORD", "betfair.password", "secret", "secret"),
    EnvCase("BETFAIR_APP_KEY", "betfair.app_key", "appkey123", "appkey123"),
    EnvCase("BETFAIR_CERT_FILE", "betfair.cert_file", "/tmp/bf.crt", "/tmp/bf.crt"),
    EnvCase("BETFAIR_CERT_KEY", "betfair.cert_key", "/tmp/bf.key", "/tmp/bf.key"),
    EnvCase("BETFAIR_CERT_PEM_SSM_PARAM", "betfair.cert_pem_ssm_param", "/bf/cert", "/bf/cert"),
    EnvCase("BETFAIR_KEY_PEM_SSM_PARAM", "betfair.key_pem_ssm_param", "/bf/key", "/bf/key"),
    EnvCase("BETFAIR_LOOKAHEAD_HOURS", "betfair.lookahead_hours", "72", 72),
    EnvCase("BACKUP_REMOTE", "backup.remote", "r2:odds-backups", "r2:odds-backups"),
    EnvCase("ODDS_BACKUP_DIR", "backup.dir", "/srv/backups", Path("/srv/backups")),
    EnvCase("BACKUP_DIR", "backup.dir", "/srv/dumps", Path("/srv/dumps")),
    EnvCase("BACKUP_KEEP_DAILY", "backup.keep_daily", "3", 3),
    EnvCase("BACKUP_KEEP_WEEKLY", "backup.keep_weekly", "2", 2),
    EnvCase("BACKUP_KEEP_LOCAL_NIGHTLY", "backup.keep_local_nightly", "3", 3),
    EnvCase("BACKUP_LOCAL_LABELLED_DAYS", "backup.local_labelled_days", "5", 5),
    EnvCase("BACKUP_REMOTE_LABELLED_DAYS", "backup.remote_labelled_days", "60", 60),
    EnvCase("BACKUP_LABELLED_PREFIX", "backup.labelled_prefix", "labelled/", "labelled/"),
    EnvCase("BACKUP_FREE_SPACE_FACTOR", "backup.free_space_factor", "3", 3.0),
    EnvCase("BACKUP_FREE_SPACE_FLOOR_GB", "backup.free_space_floor_gb", "8", 8.0),
    EnvCase("DISK_WATCH_PATHS", "alerts.disk_watch_paths", "/,/mnt/c", "/,/mnt/c"),
    EnvCase("DISK_MIN_FREE_GB", "alerts.disk_min_free_gb", "40", 40.0),
    EnvCase("AGENT_MODEL", "agent.model", "claude-opus-4-1", "claude-opus-4-1"),
]


class TestEnvVarMapping:
    @pytest.mark.parametrize(
        ("env_name", "path", "raw", "expected", "alongside"),
        ENV_VAR_MAPPING,
        ids=[case.env_name for case in ENV_VAR_MAPPING],
    )
    @pytest.mark.parametrize("origin", ["environment", "env_file"])
    def test_env_var_sets_its_nested_field(
        self,
        env_name: str,
        path: str,
        raw: str,
        expected: object,
        alongside: Mapping[str, str],
        origin: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        variables = {"DATABASE_URL": DATABASE_URL, **alongside, env_name: raw}
        monkeypatch.chdir(tmp_path)
        if origin == "env_file":
            (tmp_path / ".env").write_text("".join(f"{k}={v}\n" for k, v in variables.items()))
            variables = {}

        with patch.dict(os.environ, variables, clear=True):
            settings = Settings()

        assert attrgetter(path)(settings) == expected

    def test_every_section_field_has_a_mapping_case(self) -> None:
        mapped = {case.path for case in ENV_VAR_MAPPING}
        fields = {"project_root"} | {
            f"{name}.{sub}"
            for name, section in Settings.sections().items()
            for sub in section.model_fields
        }

        assert mapped == fields

    def test_every_model_field_of_settings_is_a_section(self) -> None:
        models = {
            name
            for name, field in Settings.model_fields.items()
            if isinstance(field.annotation, type) and issubclass(field.annotation, BaseModel)
        }

        assert models == set(Settings.sections())


class TestEnvFileSuppression:
    def test_env_file_none_ignores_a_populated_env_file(
        self, polluted_env_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        with patch.dict(os.environ, {"DATABASE_URL": DATABASE_URL}, clear=True):
            suppressed = Settings(_env_file=None)
            monkeypatch.chdir(empty)
            defaults = Settings()

        assert suppressed.model_dump() == defaults.model_dump()
        assert suppressed.alerts.discord_webhook_url is None
        assert suppressed.alerts.alert_enabled is False
