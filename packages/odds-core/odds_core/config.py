"""Configuration management using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from odds_core.job_specs import default_bootstrap_jobs, default_heartbeat_expectations
from odds_core.sports import SportKey


class ConfigSection(BaseModel):
    """A section of Settings, read from the variables named ``<env_prefix><FIELD>``.

    A field with a string ``validation_alias`` is read from that full name instead.
    """

    env_prefix: ClassVar[str] = ""


class APIConfig(ConfigSection):
    """The Odds API configuration."""

    env_prefix = "ODDS_API_"

    key: str | None = Field(default=None, description="A single Odds API key")
    keys: str | None = Field(
        default=None, description="Comma-separated API keys, in index order (overrides key)"
    )
    key_index_by_sport: dict[str, int] = Field(
        default={"basketball_nba": 1},
        description="Index into the keys of the key each sport spends; absent sports use index 0",
    )
    acquisition_key_index: int | None = Field(
        default=None,
        description="Index into the keys of the key every backfill manifest spends, whatever its sport",
    )
    base_url: str = Field(
        default="https://api.the-odds-api.com/v4", description="Base URL for The Odds API"
    )

    @property
    def key_list(self) -> list[str]:
        """The configured keys in index order: ``keys`` when set, else ``key``."""
        if self.keys:
            return [k.strip() for k in self.keys.split(",") if k.strip()]
        return [self.key] if self.key else []

    def key_index_for(self, sport: str | None) -> int:
        """Index of the key ``sport`` spends: its ``key_index_by_sport`` entry, 0 by default."""
        return self.key_index_by_sport.get(sport, 0) if sport else 0

    def key_for(self, sport: str | None) -> str:
        """The key ``sport`` spends."""
        return self._key_at(self.key_index_for(sport), f"{sport} spends")

    def acquisition_key(self) -> str:
        """The key every backfill manifest spends."""
        if self.acquisition_key_index is None:
            raise ValueError(
                "No Odds API acquisition key configured: set ODDS_API_ACQUISITION_KEY_INDEX "
                "to the index of the key the backfill spends"
            )
        return self._key_at(self.acquisition_key_index, "backfill spends")

    def _key_at(self, index: int, spender: str) -> str:
        keys = self.key_list
        if not keys:
            raise ValueError("No Odds API key configured: set ODDS_API_KEYS or ODDS_API_KEY")
        if index >= len(keys):
            raise ValueError(
                f"{spender} Odds API key index {index} but {len(keys)} key(s) are "
                "configured: set ODDS_API_KEYS to one key per index"
            )
        return keys[index]


class DatabaseConfig(ConfigSection):
    """Database connection configuration."""

    env_prefix = "DATABASE_"

    url: str = Field(..., description="PostgreSQL connection URL")
    pool_size: int = Field(default=5, description="Database connection pool size")
    agent_url: str | None = Field(
        default=None,
        validation_alias="AGENT_DATABASE_URL",
        description="DSN of the restricted odds_agent role the agent subprocess runs as",
    )
    web_url: str | None = Field(
        default=None,
        validation_alias="WEB_DATABASE_URL",
        description="DSN of the read-only odds_web role the web UI runs as; the UI has no other",
    )
    prod_url: str | None = Field(
        default=None,
        validation_alias="PROD_DATABASE_URL",
        description="Source database of `odds copy from-prod`",
    )
    local_url: str | None = Field(
        default=None,
        validation_alias="LOCAL_DATABASE_URL",
        description="Target database of `odds copy from-prod`",
    )


_US_BOOKMAKERS: tuple[str, ...] = (
    "pinnacle",
    "circasports",
    "draftkings",
    "fanduel",
    "betmgm",
    "williamhill_us",  # Caesars
    "betrivers",
    "bovada",
)

_UK_BOOKMAKERS: tuple[str, ...] = (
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
)


# Pinnacle and the UK retail books the Odds API prices for NBA (probed 2026-10-31, region uk).
_NBA_BOOKMAKERS: tuple[str, ...] = (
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
)


class DataCollectionConfig(ConfigSection):
    """Data collection parameters."""

    sports: list[SportKey] = Field(
        default=["soccer_epl", "baseball_mlb", "basketball_nba"], description="Sports to track"
    )
    bookmakers: dict[SportKey, list[str]] = Field(
        default_factory=lambda: {
            "soccer_epl": list(_UK_BOOKMAKERS),
            "baseball_mlb": list(_US_BOOKMAKERS),
            "basketball_nba": list(_NBA_BOOKMAKERS),
        },
        description="Odds API bookmaker keys requested per sport; at most 10 cost one region",
    )
    markets: list[str] = Field(
        default=["h2h", "spreads", "totals"], description="Markets to collect"
    )
    regions: list[str] = Field(default=["us"], description="Regions for odds data")

    def bookmakers_for(self, sport: str) -> list[str]:
        bookmakers = self.bookmakers.get(sport)
        if bookmakers is None:
            raise ValueError(f"No Odds API bookmakers configured for sport {sport!r}")
        return bookmakers


class SchedulerConfig(ConfigSection):
    """Scheduler backend configuration."""

    env_prefix = "SCHEDULER_"

    backend: str = Field(
        default="local",
        description="Scheduler backend: 'aws' or 'local'",
    )
    dry_run: bool = Field(
        default=False,
        description="Enable dry-run mode for scheduler (log operations without executing)",
    )
    lookahead_days: int = Field(
        default=7,
        description="How many days ahead to check for games when scheduling",
    )
    bootstrap_jobs: list[str] = Field(
        default_factory=default_bootstrap_jobs,
        description="Jobs to bootstrap when starting the local scheduler",
    )


class AWSConfig(ConfigSection):
    """AWS-specific configuration (only needed when scheduler_backend='aws')."""

    env_prefix = "AWS_"

    region: str | None = Field(default=None, description="AWS region")
    lambda_arn: str | None = Field(
        default=None,
        description="Lambda function ARN (for self-scheduling)",
    )
    rule_prefix: str | None = Field(
        default=None,
        description="EventBridge rule name prefix (e.g. 'odds') for querying deployed schedules",
    )


class DataQualityConfig(ConfigSection):
    """Data quality and validation settings."""

    enable_validation: bool = Field(default=True, description="Enable data quality validation")


class AlertConfig(ConfigSection):
    """Alert configuration."""

    discord_webhook_url: str | None = Field(default=None, description="Discord webhook URL")
    alert_enabled: bool = Field(default=False, description="Enable alerts")
    dead_mans_switch_url: str | None = Field(
        default=None,
        description="Ping URL of an external monitor that alerts when check-health stops pinging",
    )

    # Quota monitoring thresholds
    quota_warning_threshold: float = Field(
        default=0.2,
        description="Trigger warning when API quota falls below this fraction (0-1)",
    )
    quota_critical_threshold: float = Field(
        default=0.1,
        description="Trigger critical alert when API quota falls below this fraction (0-1)",
    )

    # Data staleness monitoring
    stale_data_hours: int = Field(
        default=2,
        description="Minimum active hours without a source's rows before a stale data alert",
    )
    stale_cadence_multiplier: float = Field(
        default=3.0,
        description="Polling intervals of a source's job that may pass without rows before alert",
    )

    stale_last_interval_multiplier: float = Field(
        default=1.5,
        description="Intervals the job chose at its last write that may pass before alert",
    )
    stale_reminder_minutes: int = Field(
        default=360,
        description="Minutes between repeats of an alert while its condition holds (stale source, failing job, health-check warning)",
    )

    betfair_close_lookback_hours: int = Field(
        default=24,
        description="Hours after kick-off an EPL event is still checked for a live Betfair close",
    )

    # Data quality monitoring
    data_quality_error_threshold: int = Field(
        default=10,
        description="Number of error/critical data quality issues in 24h before triggering alert",
    )

    # Job heartbeat monitoring: max hours between completions before alerting.
    # Keys are persisted heartbeat identifiers, including the legacy bare names.
    heartbeat_expectations: dict[str, float] = Field(
        default_factory=default_heartbeat_expectations,
        description="Max hours between job completions before alerting (job_name -> hours)",
    )

    # Heartbeat retention
    heartbeat_retention_days: int = Field(
        default=7,
        description="Days to retain heartbeat rows in AlertHistory before purging",
    )

    # Disk space monitoring
    disk_watch_paths: str = Field(
        default="",
        description="Comma-separated paths whose free space the health check and the backup job watch; empty skips the check",
    )
    disk_min_free_gb: float = Field(
        default=30.0,
        gt=0,
        description="Free space in GB below which a watched path raises a critical alert",
    )

    @property
    def disk_watch_path_list(self) -> list[Path]:
        return [Path(p.strip()) for p in self.disk_watch_paths.split(",") if p.strip()]


class PolymarketConfig(ConfigSection):
    """Polymarket prediction market configuration."""

    env_prefix = "POLYMARKET_"

    gamma_base_url: str = Field(
        default="https://gamma-api.polymarket.com", description="Gamma API base URL"
    )
    clob_base_url: str = Field(
        default="https://clob.polymarket.com", description="CLOB API base URL"
    )
    enabled: bool = Field(default=True, description="Enable Polymarket data collection")


class BetfairConfig(ConfigSection):
    """Betfair Exchange API configuration.

    Read-only ingestion via the delayed application key. The free delayed key
    returns prices with a 1-180s variable lag — sufficient as a sharp benchmark
    for pre-match decisions made hours before kickoff.

    Authentication: cert-based non-interactive login is the production path.
    For dev/local probes, leaving cert paths unset falls back to interactive
    login (which prompts 2FA if enabled — not viable unattended).
    """

    env_prefix = "BETFAIR_"

    enabled: bool = Field(default=False, description="Enable Betfair Exchange ingestion")
    username: str | None = Field(default=None, description="Betfair account username")
    password: str | None = Field(default=None, description="Betfair account password")
    app_key: str | None = Field(default=None, description="Betfair application key (delayed)")
    cert_file: str | None = Field(default=None, description="Path to client SSL cert (.crt)")
    cert_key: str | None = Field(default=None, description="Path to client SSL key (.key)")

    # SSM SecureString parameter names holding the cert/key PEM contents.
    # When set, the Lambda materializes them into ``/tmp`` at cold start and
    # uses those paths (taking precedence over ``cert_file``/``cert_key``).
    # Lets the cert rotate without redeploying the container image.
    cert_pem_ssm_param: str | None = Field(
        default=None,
        description="SSM SecureString parameter holding the cert PEM (Lambda-only)",
    )
    key_pem_ssm_param: str | None = Field(
        default=None,
        description="SSM SecureString parameter holding the key PEM (Lambda-only)",
    )

    # Look-ahead window for event discovery (covers an EPL gameweek + MLB week)
    lookahead_hours: int = Field(
        default=168, description="Hours ahead to look when discovering events"
    )

    @model_validator(mode="after")
    def _require_creds_when_enabled(self) -> BetfairConfig:
        if self.enabled:
            missing = [
                name
                for name, value in (
                    ("BETFAIR_USERNAME", self.username),
                    ("BETFAIR_PASSWORD", self.password),
                    ("BETFAIR_APP_KEY", self.app_key),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    f"BETFAIR_ENABLED=true but credentials missing: {', '.join(missing)}"
                )
        return self


class BackupConfig(ConfigSection):
    """Nightly production database backup and its off-host copy."""

    model_config = ConfigDict(populate_by_name=True)

    env_prefix = "BACKUP_"

    remote: str | None = Field(
        default=None,
        description="rclone destination for nightly dumps, e.g. 'r2:odds-backups'; unset skips the job",
    )
    dir: Path = Field(
        default=Path.home() / "backups",
        validation_alias="ODDS_BACKUP_DIR",
        description="Local directory scripts/backup-prod-db.sh writes dumps to",
    )
    keep_daily: int = Field(
        default=14, ge=1, description="Days whose newest nightly dump is kept on the remote"
    )
    keep_weekly: int = Field(
        default=8, ge=0, description="ISO weeks whose newest nightly dump is kept on the remote"
    )
    keep_local_nightly: int = Field(
        default=2, ge=1, description="Newest nightly dumps kept on the host, once on the remote"
    )
    local_labelled_days: int = Field(
        default=7,
        ge=0,
        description="Days a labelled dump stays on the host before it is deleted, once on the remote",
    )
    remote_labelled_days: int = Field(
        default=90, ge=1, description="Days a labelled dump is kept on the remote"
    )
    labelled_prefix: str = Field(
        default="manual/", description="Remote prefix labelled dumps are copied under"
    )
    free_space_factor: float = Field(
        default=2.0,
        gt=0,
        description="Multiple of the newest existing dump's size that must be free before a dump",
    )
    free_space_floor_gb: float = Field(
        default=5.0, gt=0, description="Free space in GB required when no dump exists yet"
    )

    @field_validator("dir", mode="after")
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        return value.expanduser()


class LoggingConfig(ConfigSection):
    """Logging configuration."""

    env_prefix = "LOG_"

    level: str = Field(default="INFO", description="Logging level")
    file: str = Field(default="logs/odds_pipeline.log", description="Log file path")


class AgentConfig(ConfigSection):
    """Betting-agent subprocess configuration."""

    env_prefix = "AGENT_"

    model: str = Field(
        default="claude-sonnet-4-6", description="Claude model the agent subprocess runs"
    )


class Settings(BaseSettings):
    """
    Composed application settings loaded from environment variables.

    Configuration is organized into logical sections for better maintainability.
    Each section can be independently configured and tested.

    Example usage:
        settings = get_settings()
        api_key = settings.api.key
        db_url = settings.database.url
        bookmakers = settings.data_collection.bookmakers_for("soccer_epl")
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Repository root (walk up from packages/odds-core/odds_core/config.py)
    project_root: Path = Field(default=Path(__file__).resolve().parents[3])

    # Composed configuration sections
    api: APIConfig = Field(default_factory=APIConfig)
    database: DatabaseConfig
    data_collection: DataCollectionConfig = Field(default_factory=DataCollectionConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    aws: AWSConfig = Field(default_factory=AWSConfig)
    data_quality: DataQualityConfig = Field(default_factory=DataQualityConfig)
    alerts: AlertConfig = Field(default_factory=AlertConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    polymarket: PolymarketConfig = Field(default_factory=PolymarketConfig)
    betfair: BetfairConfig = Field(default_factory=BetfairConfig)
    backup: BackupConfig = Field(default_factory=BackupConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)

    @property
    def alerts_deliverable(self) -> bool:
        return self.alerts.alert_enabled and not self.scheduler.dry_run

    @classmethod
    def sections(cls) -> dict[str, type[ConfigSection]]:
        """The section classes by field name."""
        return {
            name: field.annotation
            for name, field in cls.model_fields.items()
            if isinstance(field.annotation, type) and issubclass(field.annotation, ConfigSection)
        }

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        dotenv = cast(DotEnvSettingsSource, dotenv_settings)
        sections = cls.sections()
        section_env = [
            _SectionSource(
                settings_cls,
                name,
                EnvSettingsSource(_as_settings_cls(section), env_prefix=section.env_prefix),
            )
            for name, section in sections.items()
        ]
        section_dotenv = [
            _SectionSource(
                settings_cls,
                name,
                DotEnvSettingsSource(
                    _as_settings_cls(section),
                    env_file=dotenv.env_file,
                    env_file_encoding=dotenv.env_file_encoding,
                    env_prefix=section.env_prefix,
                ),
            )
            for name, section in sections.items()
        ]
        return (
            init_settings,
            env_settings,
            *section_env,
            dotenv_settings,
            *section_dotenv,
            file_secret_settings,
        )


def _as_settings_cls(section: type[ConfigSection]) -> type[BaseSettings]:
    # The env and dotenv sources read only model_fields and model_config, which a plain
    # model has too, so each section reuses their name, alias and JSON handling.
    return cast(type[BaseSettings], section)


class _SectionSource(PydanticBaseSettingsSource):
    """Nests the values a source reads for one section under that section's field."""

    def __init__(
        self, settings_cls: type[BaseSettings], field_name: str, source: PydanticBaseSettingsSource
    ) -> None:
        super().__init__(settings_cls)
        self._field_name = field_name
        self._source = source

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        return {self._field_name: self._source()}


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()  # type: ignore[call-arg]


def reset_settings_cache() -> None:
    """Clear cached settings; primarily for testing overrides."""
    get_settings.cache_clear()
