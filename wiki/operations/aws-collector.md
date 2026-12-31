---
type: reference
title: AWS collector
description: What the temporary AWS collector consists of — its Terraform directories and their state bucket, VM, permissions, secrets, setup, dumps and the order of teardown.
sources:
  - scripts.collector
  - deployment/collector/storage/main.tf
  - deployment/collector/vm/main.tf
  - deployment/aws/bootstrap/main.tf
  - deployment/aws/bootstrap/s3_models.tf
  - deployment/collector/setup.sh
  - deployment/collector/start.sh
  - deployment/collector/dump.sh
  - deployment/collector/usage.sh
  - deployment/collector/status.sh
  - deployment/collector/cron_jobs.py
  - deployment/collector/odds-collector.service
  - deployment/collector/odds-oddsportal.service
  - deployment/collector/odds-collector-dump.service
  - deployment/collector/odds-collector-dump.timer
  - deployment/collector/odds-collector-dump-alert.service
  - deployment/collector/notify.py
  - schedules/aws.env
status: stable
---

# AWS collector

The collector is one EC2 VM that runs the [local scheduler](../scheduling/local-scheduler.md), the [OddsPortal collector](../collection/oddsportal-collector.md) and the Compose Postgres while the production host is unreachable. The steps are in [Collect on AWS](howto-collect-on-aws.md), and the decision is [ADR-0030](../../docs/adr/0030-collect-on-aws-while-production-is-unreachable.md).

## Terraform

Two directories under `deployment/collector/` have their own state, so destroying one cannot touch the other.

- `deployment/collector/storage/main.tf` holds the dump bucket: private, encrypted, versioned and protected by `prevent_destroy`. `scripts.collector` never destroys it.
- `deployment/collector/vm/main.tf` holds the VM, its role and its security group, in the London region. The security group has no inbound rule; access is through Session Manager. The role can read only the collector's parameters. In the bucket it can read and write `dumps/` and write `usage/`, nothing else. A newer machine image does not replace a running VM.

CI checks the formatting and validity of both directories ([CI/CD workflows](ci-cd-workflows.md)).

### State bucket

Both directories keep their state in the S3 bucket `odds-scheduler-terraform-state` in `eu-west-1`, locked by a lock file in the bucket (`use_lockfile`). `deployment/aws/bootstrap/main.tf` declares that bucket: versioned, encrypted, private and protected by `prevent_destroy`. Its directory is applied by hand and keeps its own state in a committed file, because the bucket cannot hold the state that creates it (`deployment/aws/bootstrap/README.md`). `deployment/aws/bootstrap/s3_models.tf` declares a second bucket there, which holds old EPL model files that no code reads. CI does not check this directory.

## Size

The VM's type is `instance_type` in `deployment/collector/vm/main.tf`. The run of 24–30 December 2026, on 4 GB, measured what it has to hold:

- **Memory:** the most that could not be reclaimed was 1,232 MB on 28 December, up from 1,009 MB on 24 December. `free` showed use still rising when the run ended, and no reading showed swap in use.
- **CPU:** about 2% on average.

Setup adds 2 GB of swap (`deployment/collector/setup.sh`). Each run ends by storing its own [usage history](#teardown).

## Secrets

`scripts.collector.load_secrets` reads the operator's `.env` and certificate files. `scripts.collector.put_parameter` stores them as three SecureString parameters under `/odds-collector/`, and `down` deletes them. They never pass through Terraform or a command line. The VM keeps its copy in files only the service user can read, on an encrypted disk. The VM's alerts use the collector's own webhook and ping URL (`scripts.collector.ALERT_SETTINGS`).

## Setup

`up` runs `scripts.collector.setup_script` on the VM through SSM. It fetches the commit and runs that commit's `deployment/collector/setup.sh`, which can be rerun:

1. Installs pinned versions of Docker Compose, uv and Python, adds swap and fetches the secrets, while a running scheduler carries on.
2. Stops the scheduler, and dumps the database if it already has a schema.
3. Checks out the commit, installs its dependencies and migrates the database.
4. Runs each fixed-cron job once, with retries (`deployment/collector/cron_jobs.py`). ESPN's schedules create most leagues' [events](../foundations/glossary.md#event), and without events the collectors lie [dormant](../scheduling/decision-engine.md#dormancy). A job that keeps failing is named in a warning. The runs already booked are cleared when an earlier setup lacked events or a secret has changed, so every job runs at once.
5. Starts `odds-collector.service`, and with it `odds-oddsportal.service`, through `deployment/collector/start.sh`, which fails if either does not stay up, then the timer of the hourly dump.

The VM records the commit it was last set up at in full, and drops the record before a migration. A failure before the migration goes back to that commit and starts it. Without a record, `start.sh` refuses and a reboot starts nothing, so a failure during or after the migration leaves the scheduler stopped, and `up` says so. A lock on the VM lets one setup or dump run at a time. A setup waits 2 minutes for it, a final dump 10 and an hourly dump 15, before failing. The detail is in `/var/log/odds-collector-setup.log` there.

The service loads both [schedule profiles](../foundations/configuration.md#schedule-profiles), so the profile alone decides what runs, and it restarts after a crash or a reboot. `odds-oddsportal.service`, installed by `deployment/collector/setup.sh`, is wanted by and part of `odds-collector.service`, so it starts, stops and restarts with it; it collects the leagues the profile lists.

## Dumps

`deployment/collector/dump.sh` stores a `pg_dump` archive as `dumps/<UTC time>-<label>-<migration>.dump`, after converting the whole archive to SQL to prove it is readable, then downloads it again and compares the two. Only when all of that worked does it print the key and record it on the VM as the latest good dump.

- `odds-collector-dump.timer` takes one every hour, so losing the VM loses at most about an hour of data. A failure, or a dump still running after its time limit, starts `odds-collector-dump-alert.service`, which alerts through `deployment/collector/notify.py`. If Discord refuses the alert, only the journal shows it; the next failed dump alerts again.
- `up` takes one before it upgrades an existing database, and `down` takes the final one.

The dumps are full copies and none is deleted, because after the VM is lost the latest one is the only copy.

## Teardown

`scripts.collector.down` follows this order:

1. Shows the destroy plan and asks for confirmation.
2. Stops the scheduler, which stops the OddsPortal collector with it, and takes the final dump. Then `deployment/collector/usage.sh` stores the VM's CPU, memory and swap history, sampled every 10 minutes by `sysstat`, as text in `usage/<UTC time>.txt` in the dump bucket. If that fails, `down` prints a warning and carries on.
3. Checks from the operator's side that the dump is in the bucket and not empty.
4. Destroys the VM directory's resources, then deletes the parameters.

A failure in step 2 or 3 destroys nothing and starts the scheduler again through `deployment/collector/start.sh`; the message says whether that worked. A failure in step 4 leaves it stopped. `--skip-final-dump` leaves steps 2 and 3 out, so it saves no usage history either.

## Related

- [Collect on AWS while production is unreachable](howto-collect-on-aws.md)
- [Where each job runs](../scheduling/job-deployment-matrix.md)
- [Databases and environments](../foundations/databases-and-environments.md)
