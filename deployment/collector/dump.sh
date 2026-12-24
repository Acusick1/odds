#!/usr/bin/env bash
# Dumps the collector's database to S3 and reads the stored copy back in full.
#
# Usage (on the VM): dump.sh <label>
#
# The last line of a successful run is DUMP_KEY=<S3 key>. The key ends with the migration the
# database was at, which is the schema the dump holds.

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[a-z-]+$ ]]; then
    echo "usage: $0 <label>" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export AWS_DEFAULT_REGION=eu-west-2
state="${ODDS_COLLECTOR_STATE:-/var/lib/odds-collector}"

# setup.sh and the final dump hold the lock themselves when they call this.
if [[ -z "${COLLECTOR_LOCKED:-}" ]]; then
    exec 9>/run/odds-collector.lock
    if ! flock -w 900 9; then
        echo "dump.sh: another setup or dump has run for 15 minutes" >&2
        exit 1
    fi
fi

# After a reboot the timer can run a missed dump before Postgres accepts connections.
for _ in $(seq 60); do
    docker compose exec -T postgres pg_isready -U postgres -d odds >/dev/null 2>&1 && break
    sleep 2
done

account="$(aws sts get-caller-identity --query Account --output text)"
bucket="odds-collector-dumps-$account"
revision="$(docker compose exec -T postgres psql -U postgres -d odds -v ON_ERROR_STOP=1 \
    -Atc 'select version_num from alembic_version')"
key="dumps/$(date -u +%Y%m%dT%H%M%SZ)-$1-$revision.dump"

work="$(mktemp -d /var/tmp/odds-dump.XXXXXX)"
trap 'rm -rf "$work"' EXIT

docker compose exec -T postgres pg_dump -U postgres -Fc odds >"$work/local.dump"
# Listing an archive reads only its header, so convert all of it to SQL.
docker compose exec -T postgres pg_restore -f /dev/null <"$work/local.dump"
aws s3 cp --only-show-errors "$work/local.dump" "s3://$bucket/$key"
aws s3 cp --only-show-errors "s3://$bucket/$key" "$work/stored.dump"
cmp "$work/local.dump" "$work/stored.dump"
mkdir -p "$state"
echo "$key" >"$state/last-dump"

echo "dump.sh: stored $(du -h "$work/stored.dump" | cut -f1) as s3://$bucket/$key" >&2
echo "DUMP_KEY=$key"
