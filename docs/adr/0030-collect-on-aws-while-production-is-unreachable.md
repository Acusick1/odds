---
status: accepted
---

# Collect on AWS while the production host is unreachable

This amends [ADR-0008](0008-mini-pc-is-production.md), which runs every scheduled job on the mini-PC. The rest of ADR-0008 stands: the mini-PC database is the only production database.

## Context

- When the mini-PC loses its connection, all collection stops. Most live retail and exchange prices have no historical source, so what is missed is lost.
- The dormant Lambda stack ADR-0008 kept in reserve no longer fits. It covers the EPL only, and Lambda stops a run at 15 minutes while a job may take 20. The Betfair login is shared inside one long-lived process.
- Only the mini-PC held the list of leagues production collects, until the schedule profiles (#1055).

## Decision

Made by the user in the planning for #1054.

- **A temporary collector may run on AWS while the mini-PC is unreachable.** It is one VM in the London region running the same scheduler and Compose Postgres as production, created and destroyed by one local script.
- **It only collects.** It runs no candidate and places no bet, so decisions and bets exist only in production.
- **Its database starts empty and is not production.** Its data reaches production as a dump, merged there (#1058).
- **The dumps outlive the VM,** in a bucket the script never destroys. The VM is not destroyed without a readable final dump unless the operator overrides that.
- **Failover is by hand.** Starting the collector automatically could leave both hosts collecting after a false alarm.

Alternatives considered: extending the Lambda stack, which needs about 40 rules and a separate database; and a Fargate container, which needs an image pipeline and a managed database.

## Consequences

- Games decided during an outage give no live forward-test evidence.
- When the mini-PC returns it resumes by itself, so both hosts collect for a while. The merge has to accept that overlap.
- The Lambda stack has no remaining purpose, and #624 deletes it.
- A second place can run the scheduler, so a change to the job set has to consider the AWS profile too.

## Evidence

- Issues: #1054 (spec and decisions), #1055 (schedule profiles), #1056 (this collector).
- Code: `scripts/collector.py`, `deployment/collector/`, `schedules/aws.env`.
