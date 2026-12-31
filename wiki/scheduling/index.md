---
title: Scheduling
description: The job registry and where each job runs, self-scheduling and its decision engine, and the backend that books and runs them.
---

# Scheduling

Every data job is registered once, decides its own next run, and books that run through the scheduler backend, as an APScheduler schedule in Postgres. Production runs every job on the production host's local scheduler. This area covers the registry, the decision logic, the backend, and the how-tos for adding and running jobs.

<!-- pages:start -->
### Reference

- [Job registry](job-registry.md) — Which jobs exist in the registry, bootstrap and smoke policies, which jobs are per sport and how compound names are built, and what JobContext carries.
- [Local scheduler](local-scheduler.md) — The APScheduler-on-Postgres backend, its scheduling primitives, the odds scheduler commands, bootstrap jobs and the cron table.
- [Scheduler backends](scheduler-backends.md) — The SchedulerBackend interface, how a backend is selected, and its health checks.
- [Scheduling decision engine](decision-engine.md) — decide_forward and decide_backward and their resilient wrappers, CadenceConfig and per-job cadences, lead runs before kick-offs, overnight windows, and the self_schedule and kick-off helpers.
- [Where each job runs](job-deployment-matrix.md) — The production host and its job set, the per-job sport and schedule table, heartbeat writers, and how to see what is booked.

### Explanation

- [Self-scheduling](self-scheduling.md) — Why jobs book their own next run instead of a fixed cron, the pre-schedule, work and re-schedule pattern, and how each job's failure policy can end its chain.

### How-to guides

- [Add a scheduler job](howto-add-scheduler-job.md) — Steps to add a job (entry point, registry, per-league, league allowlist or cron registration, self-scheduling, alert wrapper and heartbeat, production bootstrap and matrix update) and the traps in each.
- [Run the scheduler as a systemd service](howto-run-scheduler-service.md) — Install the scheduler's and the OddsPortal collector's systemd units on the production host, optionally keep WSL running from Windows boot, and redeploy production (the scheduler and the web UI) with deploy.sh.
<!-- pages:end -->
