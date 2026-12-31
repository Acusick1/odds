---
type: howto
title: Run the scheduler as a systemd service
description: Install the scheduler's and the OddsPortal collector's systemd units on the production host, optionally keep WSL running from Windows boot, and redeploy production (the scheduler and the web UI) with deploy.sh.
sources:
  - odds-scheduler.service
  - odds-oddsportal.service
  - deploy.sh
  - odds_web.grants
  - odds_web.role_check
  - docker-compose.yml
status: stable
---

# Run the scheduler as a systemd service

Run the [local scheduler](local-scheduler.md) and the [OddsPortal collector](../collection/oddsportal-collector.md) on the production host under systemd and redeploy them with a script that proves changed jobs run before restarting. The scheduler runs every scheduled job, the collector sends every OddsPortal request, and their Postgres is the production database ([Where each job runs](job-deployment-matrix.md), [ADR-0008](../../docs/adr/0008-mini-pc-is-production.md)).

The AWS rules must stay disabled, or both hosts collect. `odds scheduler list-jobs --backend aws` shows their state ([Deployed state](job-deployment-matrix.md#deployed-state)).

## Install the unit

1. **Edit `odds-scheduler.service` and `odds-oddsportal.service`** (repo root): set `User`, `WorkingDirectory` (the repo root) and the absolute `uv` path in `ExecStart` (`uv run odds scheduler start` and `uv run odds scrape collect`). systemd needs an absolute executable path; `which uv` shows it.
   - Settings read `.env` from `WorkingDirectory`, so the unit sets no `EnvironmentFile=`. systemd does not expand `${VAR}` in one, and its values would override `.env`.
   - To take the schedule from a committed [schedule profile](../foundations/configuration.md#schedule-profiles) instead of `.env`, add `Environment=UV_ENV_FILE=schedules/production.env` under `[Service]`. First compare the profile with the host's `.env`, whose schedule settings it overrides. Give `odds-oddsportal.service` and `odds-web.service` the same line, since the web UI reads the configured leagues too.
2. **Install and start.**
   ```bash
   sudo cp odds-oddsportal.service odds-scheduler.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now odds-scheduler
   ```
   - `Restart=always` with `RestartSec=5` restarts each after a crash or reboot.
   - The scheduler's unit `Wants=` the collector's, so starting it starts both. The collector's unit is `PartOf=` the scheduler's, so stopping or restarting the scheduler does the same to the collector and the sudo rules below need nothing for it.
3. **Let the deploying user restart the service without a password.** `deploy.sh` restarts the unit (and stops it before a pending migration) through `sudo` and, with no terminal, refuses to start unless both rules exist. Create it with `sudo visudo -f /etc/sudoers.d/odds-scheduler` (replace `<deploy-user>` with the unit's `User`):
   ```
   <deploy-user> ALL=(root) NOPASSWD: /usr/bin/systemctl start odds-scheduler, /usr/bin/systemctl stop odds-scheduler, /usr/bin/systemctl restart odds-scheduler, /usr/bin/systemctl enable --now odds-scheduler, /usr/bin/systemctl daemon-reload
   ```
   - The paths must match `command -v systemctl`; `sudo -n -l` lists the rule.
4. **Check.** `systemctl status odds-scheduler odds-oddsportal`, `journalctl -u odds-scheduler -f`, `journalctl -u odds-oddsportal -f`.

## Start it at Windows boot (WSL hosts only)

If the production host runs Linux under WSL on Windows, the unit runs inside WSL, which starts only when something calls `wsl.exe` and stops once no `wsl.exe` client remains.

1. **Enable systemd in WSL.** `/etc/wsl.conf` needs `[boot]` `systemd=true`; run `wsl --shutdown` from Windows after changing it.
2. **Add a Windows Task Scheduler task.**
   - Trigger: At startup. Security: run as your Windows user, "Run whether user is logged on or not".
   - Action: `wsl.exe` with arguments `-d <distro> -- sleep infinity` (`wsl -l` lists distros). The `sleep` keeps a client attached so WSL stays up.
   - Settings: clear "Stop the task if it runs longer than", and restart it on failure.
3. **Check after a reboot.** Leave the machine at the login screen for a few minutes, then sign in and compare `systemctl show odds-scheduler -p ActiveEnterTimestamp` with the boot time.

## Redeploy

Run `./deploy.sh` from the repo root on the production host; it is the only path to production. It works from a terminal or from a non-interactive `ssh <production-host> 'cd <repo> && ./deploy.sh'`.

1. **Preflight.** It puts `$HOME/.local/bin` (the uv installer's directory) on `PATH` and checks that `git`, `uv`, `sudo`, `systemctl` and `docker` resolve. It requires `odds-web.service` and `odds-oddsportal.service` to be installed and `odds-scheduler.service` to list the collector in `Wants=`, and without a terminal it also requires the NOPASSWD rules, each matching the complete command, for `systemctl restart` and `systemctl stop` of `odds-scheduler` ([Install the unit](#install-the-unit)) and of `odds-web` ([Set up the odds-web host](../operations/howto-set-up-odds-web-host.md)). A failed check exits before anything changes, or, on its repeat after the pull, before any service is touched; the unit check runs with or without a terminal. From a terminal without the rule, sudo prompts for a password at the restart, after the smoke run; until it is answered the checkout and environment are ahead of the running scheduler, which keeps serving the old code.
2. **Update and validate.** `git pull --ff-only`, then one re-exec of the pulled `deploy.sh`, so a deploy always runs the script it just pulled. The second run repeats the preflight, skips the pull and keeps the first run's pre-pull head and start time for the rollback commands and the restart check. It takes `UV_ENV_FILE` from the scheduler's unit, ignoring any value in the calling shell, so smoke and the job listing use the service's [schedule profile](../foundations/configuration.md#schedule-profiles). Then `uv sync`. If the `postgres` container was created from a definition other than the one the host's Compose files now give (the hash `docker compose config --hash postgres` prints against the container's `com.docker.compose.config-hash` label), or there is no container, it builds the image if the definition has one to build (`docker compose build postgres`), then stops the scheduler (`sudo systemctl stop odds-scheduler`) and the web UI (`sudo systemctl stop odds-web`) and recreates it with `docker compose up -d --wait postgres`, which returns once the `pg_isready` healthcheck passes. That restarts the database and applies any change to its settings or published port, so the scheduler misses about a minute of jobs; the `postgres_data` volume persists, so no data is lost, and no restore point is made. If `uv run alembic current` is not at head, it stops the scheduler (and with it the collector) and the web UI if they are still running, makes a restore point with `scripts/restore-point.sh pre-deploy-<short sha>` ([Back up and restore](../foundations/howto-back-up-production-database.md)), then runs `uv run alembic upgrade head`; any later failure prints which of the two are down with the commands that restore the old code, unless only the web UI is down (below) (`git checkout` the previous commit, `uv sync`, `docker compose up -d --wait postgres` on it when Postgres had been recreated, `uv run python -m odds_web.grants` on it when the grants had already been applied, start the services; `alembic downgrade` first only if the migration committed, and, when a restore point was made, the options that restore to it, for rows the migration deleted). If `docker compose config`, the `docker inspect` of the container or the image build fails, it exits without stopping either, and if `alembic current` fails it exits without stopping any service it had not already stopped. Then `SCHEDULER_DRY_RUN=true uv run odds scheduler smoke`; dry run suppresses schedule writes, Discord alerts, alert rate-limit rows and heartbeats, so the new code's `check-health` cannot report a job the running scheduler has not booked yet as a dead chain, and smoke leaves `alert_history` untouched. Then `uv run python -m odds_web.grants` applies the `odds_web` role's grants over `DATABASE_URL`, so a table the migration added to `odds_web.role_check.READ_TABLES` is readable with no manual step, and `uv run python -m odds_web.role_check` connects as the role over `WEB_DATABASE_URL` and fails unless it can read every table in the list and the query statistics, cannot write, and holds no predefined role that widens its reads ([odds-web](../operations/odds-web.md#database-access)).
3. **Restart.** `sudo systemctl restart odds-scheduler`, which restarts the collector with it, verified as in step 4 for the scheduler and then the collector, then `sudo systemctl restart odds-web` and the same verification. New code serves only from here: until the restart the running scheduler keeps every module it has loaded (the rule code and the run-candidates job among them, loaded at start), and the candidate registry and rule hashes it read then ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)), whatever the checkout holds. A scheduler whose registry cannot be read exits 1 at start, so the unit restarts and the verification below fails on the crash loop. The collector reads the registry at its own start and runs on without it when it cannot ([when the registry is read](../evaluation/candidate-registry.md#when-the-registry-is-read)).
4. **Verify.** After each restart, after 15 s, it exits non-zero, printing the unit status and the states of all three services, unless the unit is active, its `ActiveEnterTimestamp` (read as a unix timestamp) is no earlier than the start of the deploy, and its `NRestarts` has not grown (no crash loop). A web failure fails the deploy but never stops or restarts the scheduler, which is already on the new code; the message names the web UI as stopped when it is, and tells you to leave the scheduler alone, read `journalctl -u odds-web`, restart `odds-web` or rerun `./deploy.sh`, never to downgrade or check out the old code. Then it prints `odds scheduler list-jobs`.

- `set -e` aborts before the restart if migration, smoke, the grants or the role check fails. The old code keeps serving unless Postgres was recreated or a migration was pending, in which case the scheduler and the web UI were stopped first and stay down until a rerun or `sudo systemctl start odds-scheduler odds-web`.
- Dry-run makes self-scheduling a no-op, so the live schedule store is untouched, and smoke runs add nothing to the [run records](local-scheduler.md#run-records). It does not stop the jobs' own work: smoke runs each job's real `main()`. It skips `fetch-odds` and `fetch-scores` unless passed `--include-paid-api`, so a deploy spends no Odds API quota ([CLI](local-scheduler.md#cli)).
- `--ff-only` fails on a diverged checkout, so discard or commit local edits on the host first.
- A pending migration always runs with the scheduler and the web UI stopped, so no old process reads a schema it does not know. The hand-run agent's MCP server is not managed by the script and reads the database directly, and a recreate of Postgres drops its connections: do not deploy during an agent session ([Create and apply a database migration](../foundations/howto-database-migration.md)).

## Related

- [Local scheduler](local-scheduler.md)
- [Scheduler backends](scheduler-backends.md)
