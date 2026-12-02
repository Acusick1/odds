---
type: howto
title: Debug the AWS self-scheduling jobs
description: A read-only workflow for stale data or missing tiers on AWS covering rules, CloudWatch logs, database versus events, tier coverage and a safe manual invoke.
sources:
  - scripts.check_games_in_database.check_upcoming_games
  - scripts/verify-schedules.sh
  - odds_lambda.scheduling.decision
  - odds_lambda.scheduling.backends.aws
  - odds_lambda.lambda_handler.lambda_handler
  - deployment/aws/terraform/lambda.tf
  - deployment/aws/terraform/eventbridge.tf
  - odds_lambda.fetch_tier
  - odds_lambda.tier_utils.snapshot_tier
  - odds_lambda.tier_utils.snapshot_tiers
  - odds_lambda.storage.tier_validator.TierCoverageValidator
  - odds_lambda.jobs.fetch_odds
  - odds_lambda.storage.writers.OddsWriter.store_envelope
status: stable
---

# Debug the AWS self-scheduling jobs

Use when data looks stale or a tier is missing. Background: [Self-scheduling](self-scheduling.md), [Where each job runs](job-deployment-matrix.md), [Scheduler backends](scheduler-backends.md#aws-eventbridge-backend).

Deployed Lambda and rule state cannot be verified from the repo; every command below checks the live account. The AWS stack is dormant, with its rules disabled, and production runs on a single local host ([Where each job runs](job-deployment-matrix.md#dormant-aws-rules)); a disabled rule is the expected state, not a dead chain. For stale data in production, start from `odds scheduler list-jobs` on the production host and any `stale_data:<source>:<sport>:<market>` or `dead_schedule_chain` alert ([Local scheduler](local-scheduler.md#cli)).

**Safety:** against production use only read-only commands: `scripts.check_games_in_database.check_upcoming_games` and `odds validate`. Never run migrations, `odds fetch` or any write there ([Databases and environments](../foundations/databases-and-environments.md)). The Lambdas' database is the Neon archive, which `PROD_DATABASE_URL` names on existing machines; point a script at it with `DATABASE_URL="<archive_url>"` ([environments](../foundations/databases-and-environments.md#environments)).

## Where things are

Region `eu-west-1`. Scheduler function `odds-scheduler`, log group `/aws/lambda/odds-scheduler`. Rules are named `odds-{job}[-{sport}]`. Live schedule: `odds scheduler list-jobs --backend aws`. The Lambda role lacks `events:ListRules`, so listing works only from a local shell with broader credentials (#443).

## Workflow

1. **Context.** `date -u` and `grep "^DATABASE_URL=" .env`. Daily validation checks the previous day and names its file after the day it checked, so the file dated D covers D ([CI/CD workflows](../operations/ci-cd-workflows.md)).
2. **Last and next run.** The last run should fall within the job's cadence (the `cadence` field of its `odds_core.job_specs.JobSpec` record in `odds_core.job_specs.JOB_SPECS`) for the [fetch tier](../storage/fetch-tier.md#the-one-hours-to-tier-rule) of the nearest event's kick-off ([cadence](decision-engine.md#cadence)), or at one of its [lead runs](decision-engine.md#lead-runs) before a kick-off, which a run that overran its lead time books straight away. A collector with no event within 28 days (`odds_lambda.scheduling.decision.DORMANCY_HORIZON_DAYS`) only checks in (the overnight windows are per league: EPL, the five other football leagues, MLB and NBA each have one in `odds_lambda.scheduling.decision.OVERNIGHT_WINDOWS`), so a gap in snapshots with no event that close is expected ([dormancy](decision-engine.md#dormancy)). `fetch-odds` for EPL (`odds_lambda.jobs.fetch_odds.CADENCE`, its horizon in `odds_lambda.jobs.fetch_odds.SOURCE`) runs every 2 h within 3 h of a kick-off and every 3 h from 3 to 12 h; for NBA it runs 3 h and 1 h before each slate's first tip-off and in the morning ([NBA schedule](../collection/fetch-odds-job.md#nba-schedule)). `fetch-betfair-exchange` counts a kick-off from the earlier of the event's start and Betfair's ([lead runs](decision-engine.md#lead-runs)).
   ```bash
   aws events list-rules --name-prefix odds- | jq -r '.Rules[] | "\(.Name) | \(.State) | \(.ScheduleExpression)"'

   aws logs describe-log-streams --log-group-name /aws/lambda/odds-scheduler \
     --order-by LastEventTime --descending --limit 10 \
     | jq -r '.logStreams[] | "\(.lastEventTimestamp | tonumber / 1000 | strftime("%Y-%m-%d %H:%M:%S UTC")) | \(.logStreamName)"'
   ```
   A self-scheduled rule shows a one-time `cron(... <year>)` in UTC, which `odds_lambda.scheduling.backends.aws.AWSEventBridgeBackend._parse_schedule_expression` reads back as a UTC-aware time. A rule still on `rate(1 day)`, `DISABLED`, or with a past year is a dead chain ([Deployed state](job-deployment-matrix.md#deployed-state)); `scripts/verify-schedules.sh` lists them.
   If a rule is missing or never fires, check its target and the function's invoke permission, then redeploy:
   ```bash
   aws events describe-rule --name odds-fetch-odds-epl
   aws events list-targets-by-rule --rule odds-fetch-odds-epl
   ```
3. **Database vs events.** `uv run python scripts/check_games_in_database.py [N]` lists the next `N` (default 10) scheduled events in the database, not the league's real events. If events are missing, `fetch-odds` has not run; return to step 2. If an event is missing from the coverage report, see [Coverage checks](../storage/coverage-checks.md#tiercoveragevalidator) for what `missing_games` (completed API events no stored event holds as its `odds_api` id) and `validate daily` compare, and note that `check_games_in_database.py` has no sport filter and its docstring points at the NBA schedule.
4. **Tier coverage.** `odds validate game EVENT_ID` (the integer event id) or `odds validate daily --sport S --date D --verbose` (`D` is an ISO `YYYY-MM-DD` date on the league's calendar) tiers each snapshot by its time basis and its distance to the event's current kick-off; each event should span several tiers ([the tier a snapshot covers](../storage/fetch-tier.md#the-tier-a-snapshot-covers)). The scheduler and the validator use the same hours-to-tier rule ([Fetch tier](../storage/fetch-tier.md#the-one-hours-to-tier-rule)). No tier is stored: `odds_lambda.tier_utils.snapshot_tiers` derives each snapshot's tier from its time, source, time basis and market against the event's current `commence_time`, so a moved kick-off re-tiers a snapshot by itself. If every event shows one tier, check the snapshot times and time bases, not the job: `odds_lambda.storage.writers.OddsWriter.store_envelope` stores one snapshot per market of an envelope, all at the envelope's time and under the shape's time basis (`observed` for the fetch job; `odds_lambda.tier_utils.snapshot_tier` maps it) ([OddsWriter](../storage/odds-writer.md#store_envelope)).
5. **Logs.** `aws logs tail /aws/lambda/odds-scheduler --since 2h --format short | grep -i "fetch_odds\|tier"`. Look for `fetch_odds_job_started` (execution began), `fetch_odds_executing` (tier and reason, for example "Game in 7.5h: Team A vs Team B (pregame tier)"), `odds_snapshot_stored` (per event, with the book and snapshot counts), `fetch_odds_next_scheduled` and `eventbridge_rule_updated` ([fetch-odds job](../collection/fetch-odds-job.md)). Quota or alert failures do not appear in these logs: fetch-odds sends no quota alert (the health monitor does, once per condition: [Alerts](../operations/alerts.md#alert-history)), a failed booking logs `job_scheduling_failed` with the job name and sends a `scheduling_warning:fetch-odds-<suffix>` warning or a `scheduling_failure:fetch-odds-<suffix>` critical, a failed run sends the `job_failure:fetch-odds-<suffix>` critical once per outage and a missing `heartbeat:fetch-odds-<suffix>` is alerted by the health monitor ([Alerting and heartbeats](../operations/alerting-and-heartbeats.md#heartbeats)).

## Invoke manually

> [!WARNING]
> A manual invoke ingests odds, spends quota and reschedules the live rule. Against production, run it only to restart a dead chain.

```bash
echo '{"job": "fetch-odds", "sport": "soccer_epl"}' > /tmp/payload.json
aws lambda invoke --function-name odds-scheduler --payload file:///tmp/payload.json /tmp/response.json
cat /tmp/response.json

# Most recent execution logs
aws logs filter-log-events --log-group-name /aws/lambda/odds-scheduler --limit 100 | jq -r '.events[-20:] | .[] | .message'
```

The payload file avoids shell-escaping problems.

Always include `sport`; a per-league job without one raises `ValueError` ([Lambda handler](scheduler-backends.md#lambda-handler)).

## Related

- [Add a scheduler job](howto-add-scheduler-job.md)
- [Self-scheduling and the decision engine](self-scheduling.md)
