---
type: reference
title: AWS collector
description: What the temporary AWS collector consists of — its Terraform directories, VM, permissions, secrets, setup, dumps and the order of teardown.
sources:
  - scripts.collector
  - deployment/collector/storage/main.tf
  - deployment/collector/vm/main.tf
  - deployment/collector/setup.sh
  - deployment/collector/start.sh
  - deployment/collector/dump.sh
  - deployment/collector/status.sh
  - deployment/collector/cron_jobs.py
  - deployment/collector/odds-collector.service
  - schedules/aws.env
status: stable
---

# AWS collector

The collector is one EC2 VM that runs the [local scheduler](../scheduling/local-scheduler.md) and the Compose Postgres while the production host is unreachable. The steps are in [Collect on AWS](howto-collect-on-aws.md), and the decision is [ADR-0030](../../docs/adr/0030-collect-on-aws-while-production-is-unreachable.md). It shares nothing with the dormant [Lambda stack](aws-infrastructure.md) but the bucket that holds Terraform state.

## Terraform

Two directories under `deployment/collector/` have their own state, so destroying one cannot touch the other.

- `deployment/collector/storage/main.tf` holds the dump bucket: private, encrypted, versioned and protected by `prevent_destroy`. `scripts.collector` never destroys it.
- `deployment/collector/vm/main.tf` holds the VM, its role and its security group, in the London region. The security group has no inbound rule; access is through Session Manager. The role can read only the collector's parameters and read and write only the `dumps/` prefix of the bucket. A newer machine image does not replace a running VM.

CI checks the formatting and validity of both directories ([CI/CD workflows](ci-cd-workflows.md)).

## Secrets

`scripts.collector.load_secrets` reads the operator's `.env` and certificate files. `scripts.collector.put_parameter` stores them as three SecureString parameters under `/odds-collector/`, and `down` deletes them. They never pass through Terraform or a command line. The VM keeps its copy in files only the service user can read, on an encrypted disk. The VM's `.env` turns alerts off.

## Setup

`up` runs `scripts.collector.setup_script` on the VM through SSM. It fetches the commit and runs that commit's `deployment/collector/setup.sh`, which can be rerun:

1. Installs pinned versions of Docker Compose, uv and Python, adds swap and fetches the secrets, while a running scheduler carries on.
2. Stops the scheduler, and dumps the database if it already has a schema.
3. Checks out the commit, installs its dependencies and migrates the database.
4. Runs each fixed-cron job once, with retries (`deployment/collector/cron_jobs.py`). ESPN's schedules create most leagues' [events](../foundations/glossary.md#event), and without events the collectors lie [dormant](../scheduling/decision-engine.md#dormancy). A job that keeps failing is named in a warning. The runs already booked are cleared when an earlier setup lacked events or a secret has changed, so every job runs at once.
5. Starts `odds-collector.service` through `deployment/collector/start.sh`, which fails if it does not stay up.

The VM records the commit it was last set up at in full, and drops the record before a migration. A failure before the migration goes back to that commit and starts it. Without a record, `start.sh` refuses and a reboot starts nothing, so a failure during or after the migration leaves the scheduler stopped, and `up` says so. A lock keeps a second setup, or a final dump, from starting while a setup is still running on the VM. The detail is in `/var/log/odds-collector-setup.log` there.

The service loads both [schedule profiles](../foundations/configuration.md#schedule-profiles), so the profile alone decides what runs, and it restarts after a crash or a reboot.

## Dumps

`deployment/collector/dump.sh` stores a `pg_dump` archive as `dumps/<UTC time>-<label>-<migration>.dump`, downloads it again, compares the two and converts the whole archive to SQL to prove it is readable. It prints the key only when all of that worked. `up` takes a dump before it upgrades an existing database, and `down` takes the final one.

## Teardown

`scripts.collector.down` follows this order:

1. Shows the destroy plan and asks for confirmation.
2. Stops the scheduler and takes the final dump.
3. Checks from the operator's side that the dump is in the bucket and not empty.
4. Destroys the VM directory's resources, then deletes the parameters.

A failure in step 2 or 3 destroys nothing and starts the scheduler again through `deployment/collector/start.sh`; the message says whether that worked. A failure in step 4 leaves it stopped. `--skip-final-dump` leaves steps 2 and 3 out.

## Related

- [Collect on AWS while production is unreachable](howto-collect-on-aws.md)
- [Where each job runs](../scheduling/job-deployment-matrix.md)
- [Databases and environments](../foundations/databases-and-environments.md)
