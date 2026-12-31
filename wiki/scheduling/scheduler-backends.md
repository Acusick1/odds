---
type: reference
title: Scheduler backends
description: The SchedulerBackend interface, how a backend is selected, and its health checks.
sources:
  - odds_lambda.scheduling.backends.base.SchedulerBackend
  - odds_lambda.scheduling.backends.get_scheduler_backend
  - odds_lambda.scheduling.exceptions.ConfigurationError
  - odds_lambda.scheduling.health_check.HealthCheckBuilder
  - odds_lambda.scheduling.health_check.ValidationBuilder
  - odds_core.config.AWSConfig
status: stable
---

# Scheduler backends

`packages/odds-lambda/odds_lambda/scheduling/backends/` holds one ABC and one implementation, [the local scheduler](local-scheduler.md) on APScheduler. Jobs never import the concrete backend; they call `odds_lambda.scheduling.backends.get_scheduler_backend`, usually through [self-scheduling](self-scheduling.md).

## The ABC

`odds_lambda.scheduling.backends.base.SchedulerBackend` requires:

- `odds_lambda.scheduling.backends.base.SchedulerBackend.schedule_next_execution(job_name, next_time, payload=None)`, a one-shot booking; `payload` is merged into the job's context.
- `odds_lambda.scheduling.backends.base.SchedulerBackend.cancel_scheduled_execution`, `odds_lambda.scheduling.backends.base.SchedulerBackend.get_scheduled_jobs`, `odds_lambda.scheduling.backends.base.SchedulerBackend.get_job_status`.
- `odds_lambda.scheduling.backends.base.SchedulerBackend.health_check() -> BackendHealth`, `odds_lambda.scheduling.backends.base.SchedulerBackend.validate_configuration() -> ValidationResult`, `odds_lambda.scheduling.backends.base.SchedulerBackend.get_backend_name()`.

The constructor takes a dry-run flag. In dry-run mode the local implementation logs and returns, and its listings return `[]`. Return types are frozen dataclasses (`odds_lambda.scheduling.backends.base.ScheduledJob`, `odds_lambda.scheduling.backends.base.BackendHealth`, `odds_lambda.scheduling.backends.base.ValidationResult`).

## Selection

`odds_lambda.scheduling.backends.get_scheduler_backend` reads `settings.scheduler.backend` (`SCHEDULER_BACKEND`, default `local`), lowercases it, and lazy-imports the class. Any other value, `aws` included, raises `odds_lambda.scheduling.exceptions.ConfigurationError`, although the description of `odds_core.config.SchedulerConfig.backend` names `aws`; `odds scheduler start` also refuses to run. No code reads `odds_core.config.AWSConfig`. The function's dry-run flag defaults to false, so a listing built without it (as `odds scheduler list-jobs` does) is never emptied by dry-run. Each `odds_lambda.scheduling.helpers.self_schedule` call builds a fresh backend; there is no shared instance.

## Health checks

`odds_lambda.scheduling.health_check` provides `odds_lambda.scheduling.health_check.HealthCheckBuilder` (`odds_lambda.scheduling.health_check.HealthCheckBuilder.pass_check`, `odds_lambda.scheduling.health_check.HealthCheckBuilder.fail_check`, `odds_lambda.scheduling.health_check.HealthCheckBuilder.check_condition`, `odds_lambda.scheduling.health_check.HealthCheckBuilder.build`) and `odds_lambda.scheduling.health_check.ValidationBuilder`. A backend is healthy when no check failed. `odds scheduler health` and `odds scheduler test-backend` use the configured backend.

## Related

- [Self-scheduling](self-scheduling.md)
- [Where each job runs](job-deployment-matrix.md)
- [Local scheduler](local-scheduler.md)
