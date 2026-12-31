#!/usr/bin/env bash
# Restores production from pgBackRest's repository into a throwaway Postgres container and
# compares its row counts with production's.
#
# Usage (repo root, on the production host):
#   ./scripts/restore-check.sh                     # newest backup and all archived WAL
#   ./scripts/restore-check.sh <restore options>   # as scripts/restore-point.sh printed them
#
# The scratch container archives nothing, publishes no port and is removed on exit; production
# and the repository are only read. It needs free disk for a second copy of the database. Rows
# newer than the restored copy are left out of production's counts, so the two columns differ
# only by rows deleted since. Exits non-zero when they differ.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

image="$(docker compose config --images postgres)"
container="odds-restore-check-$$"
trap 'docker rm -f -v "$container" >/dev/null 2>&1 || true' EXIT

# archive_mode=off: a restored server that archived would write its own WAL into the repository.
# shellcheck disable=SC2016 # expanded inside the container
docker run -d --init --name "$container" -u postgres --shm-size 1g --env-file .env.pgbackrest \
    --entrypoint bash "$image" -c '
        set -e
        pgbackrest --stanza=odds "$@" restore
        exec postgres -c shared_preload_libraries=pg_stat_statements -c archive_mode=off
    ' restore "$@" >/dev/null

scratch() { docker exec "$container" psql -U postgres -d odds -v ON_ERROR_STOP=1 -AtF' ' -c "$1"; }
production() {
    docker compose exec -T postgres psql -U postgres -d odds -v ON_ERROR_STOP=1 -AtF' ' -c "$1" \
        </dev/null
}

echo "restore-check.sh: restoring" >&2
until [[ "$(scratch 'select pg_is_in_recovery()' 2>/dev/null)" == f ]]; do
    if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
        echo "restore-check.sh: the restore failed" >&2
        docker logs --tail 20 "$container" >&2
        exit 1
    fi
    sleep 5
done

echo "restore-check.sh: restored; counting rows" >&2
differ=0
printf '%-20s %12s %12s\n' table restored production
for table in events odds_snapshots prices candidate_decisions bets; do
    newest="$(scratch "select coalesce(max(id), 0) from $table")"
    restored="$(scratch "select count(*) from $table")"
    live="$(production "select count(*) from $table where id <= $newest")"
    printf '%-20s %12s %12s\n' "$table" "$restored" "$live"
    [[ "$restored" == "$live" ]] || differ=1
done
exit "$differ"
