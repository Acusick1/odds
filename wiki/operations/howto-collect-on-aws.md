---
type: howto
title: Collect on AWS while production is unreachable
description: Start the temporary AWS collector, check that it is collecting, move it to another commit, and save its data and destroy it once the production host is back.
sources:
  - scripts.collector
  - deployment/collector/setup.sh
  - deployment/collector/status.sh
  - deployment/collector/dump.sh
status: stable
---

# Collect on AWS while production is unreachable

When the production host cannot be reached, a temporary VM on AWS can collect in its place ([ADR-0030](../../docs/adr/0030-collect-on-aws-while-production-is-unreachable.md)). It only collects: it runs no [candidate](../foundations/glossary.md#candidate) and places no [bet](../foundations/glossary.md#bet). What it consists of is on [AWS collector](aws-collector.md).

Run every step from the repo root on a development machine with `terraform`, `git` and the AWS CLI, signed in to the AWS account.

## Start it

1. **Check that the production host is really down.** Both hosts collecting for long doubles the load on every source and the Odds API spend.
2. **Set the secrets in the local `.env`.** The script reads the settings below and names any that is missing:
   - `ODDS_API_KEYS`, the EPL key then the NBA key, separated by a comma ([keys](../collection/odds-api-client.md#retry-and-keys)). With one key, here or in `ODDS_API_KEY`, `fetch-odds-nba` fails and everything else collects;
   - `BETFAIR_USERNAME`, `BETFAIR_PASSWORD`, `BETFAIR_APP_KEY`, and the certificate paths `BETFAIR_CERT_FILE` and `BETFAIR_CERT_KEY` ([Betfair client](../collection/betfair-exchange.md));
   - `COLLECTOR_DISCORD_WEBHOOK_URL`, a webhook of the alerts channel whose name says AWS, so its alerts are not taken for production's;
   - `COLLECTOR_DEAD_MANS_SWITCH_URL`, the ping URL of a [healthchecks.io](https://healthchecks.io/docs/) check of its own, with a period and a grace time of 1 h.
3. **Read the plan.** `uv run python scripts/collector.py plan` shows what would be created and changes nothing.
4. **Create it.** `uv run python scripts/collector.py up` shows the plan again and asks for `yes`. It runs the head of `main`; `--commit` picks another pushed commit.
   - If it fails, its message says whether the VM is collecting. Fix the cause and run it again; it carries on from what exists.
   - If it ends with a warning about failed jobs, run it again. Until those jobs have worked, their leagues may collect nothing for up to a day.

## Check it

`uv run python scripts/collector.py status` prints the VM's state, the commit, the scheduled jobs, the OddsPortal collector's state and its [coverage](../collection/oddsportal-collector.md#coverage-report) of the last 3 days, the latest [snapshot](../foundations/glossary.md#snapshot) of each [source](../foundations/glossary.md#source) and [league](../foundations/glossary.md#league), the age of the latest good dump, and the newest dump in S3.

- On a run longer than a week, watch its `memory` line: use may keep rising ([measured use](aws-collector.md#size)).
- A league with no game in the next 28 days has no snapshots: its jobs are [dormant](../scheduling/decision-engine.md#dormancy) and OddsPortal lists no game to price.
- Alerts from the AWS webhook are the collector's. Besides [production's alerts](alerts.md), it sends one when an hourly dump fails. With one Odds API key, expect failure alerts from `fetch-odds-nba`, several on a day with NBA games.
- healthchecks.io alerts when the VM or its scheduler has stopped ([dead-man's switch](health-monitor.md#dead-mans-switch)). Pause its check after `down`.
- For a shell, install the [Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html), then run `aws ssm start-session --region eu-west-2 --target <instance id>`. The scheduler's log is `journalctl -u odds-collector`, the OddsPortal collector's `journalctl -u odds-oddsportal`, and the dumps' is `journalctl -u odds-collector-dump`.

If a source refuses the VM's address, leave it refused. Do not change address or use a proxy to get round it.

## Change a secret

To add the NBA key, or replace any secret, change the local `.env` and run `up` again. Every job then starts afresh with the new values.

## Move it to another commit

Run `up` again. It stops the scheduler, dumps the database, migrates it and starts the new code. If it fails before the migration, it goes back to the last commit that was set up in full. It refuses a plan that would replace the VM, because that would lose the database.

## Hand back and destroy it

1. **Let the production host resume.** Its scheduler starts by itself ([scheduler service](../scheduling/howto-run-scheduler-service.md)). Check it with `uv run odds scheduler list-jobs` there. Until step 2, both hosts read OddsPortal, each at its own full pace, so keep the overlap short.
2. **Destroy the collector.** `uv run python scripts/collector.py down` asks for `yes`, stops the scheduler, stores a final dump in S3, checks it, destroys the VM and deletes the secrets. It prints where the dump and the VM's [usage history](aws-collector.md#teardown) are.
   - If there is no usable dump, nothing is destroyed. The script starts the scheduler again and says whether that worked.
   - If destroying fails, collection has stopped but the dump is safe. Run `down` again to finish.

   > [!WARNING]
   > `down --skip-final-dump` destroys the VM without saving its data. Use it only for a VM that cannot be dumped.
3. **Keep the dump.** The data is not in production until it is [merged](howto-merge-collected-data.md).

## Related

- [AWS collector](aws-collector.md)
- [Merge collected data into production](howto-merge-collected-data.md)
- [Where each job runs](../scheduling/job-deployment-matrix.md)
