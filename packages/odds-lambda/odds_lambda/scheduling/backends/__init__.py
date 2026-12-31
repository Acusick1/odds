"""Scheduler backend implementations."""

from odds_lambda.scheduling.backends.base import (
    BackendHealth,
    JobStatus,
    ScheduledJob,
    SchedulerBackend,
    ValidationResult,
)
from odds_lambda.scheduling.exceptions import (
    BackendUnavailableError,
    CancellationFailedError,
    ConfigurationError,
    JobNotFoundError,
    SchedulerBackendError,
    SchedulingFailedError,
)


def get_scheduler_backend(dry_run: bool = False) -> SchedulerBackend:
    """
    Create the scheduler backend that ``settings.scheduler.backend`` names.

    Args:
        dry_run: Enable dry-run mode (log operations without executing)

    Raises:
        ConfigurationError: If the setting names an unknown backend
    """
    # Import settings here to avoid circular imports
    from odds_core.config import get_settings

    backend = get_settings().scheduler.backend.lower()

    if backend == "local":
        from odds_lambda.scheduling.backends.local import LocalSchedulerBackend

        return LocalSchedulerBackend(dry_run=dry_run)

    raise ConfigurationError(f"Unknown scheduler backend: {backend}. Supported: 'local'")


__all__ = [
    # Base classes and data models
    "SchedulerBackend",
    "ScheduledJob",
    "JobStatus",
    "BackendHealth",
    "ValidationResult",
    # Exceptions
    "SchedulerBackendError",
    "SchedulingFailedError",
    "CancellationFailedError",
    "BackendUnavailableError",
    "ConfigurationError",
    "JobNotFoundError",
    # Factory function
    "get_scheduler_backend",
]
