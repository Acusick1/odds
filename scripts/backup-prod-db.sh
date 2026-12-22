#!/usr/bin/env bash
# Dumps the production database before anything writes to it.
#
# Usage (repo root, on the production host):
#   ./scripts/backup-prod-db.sh <label>
#
# Writes a pg_dump custom-format archive of the compose `postgres` service's
# `odds` database to $ODDS_BACKUP_DIR (default ~/backups) as
# odds-<label>-<UTC timestamp>.dump, checks that pg_restore can read it, and
# prints its path on stdout (a summary goes to stderr). The label names what is
# about to write, e.g. pre-712 for a PR's migration or pre-deploy-<sha>.
#
# It refuses to dump when the backup directory or a path in DISK_WATCH_PATHS
# (comma-separated; read from the environment, else from .env) has less free
# space than BACKUP_FREE_SPACE_FACTOR (default 2) times the newest dump here,
# at least BACKUP_FREE_SPACE_FLOOR_GB (default 5) GB.
#
# deploy.sh runs this before every pending migration, and the backup-database
# job runs it nightly with the label `nightly`. Run it by hand before any other
# write to production (data fixes, backfills, manual SQL).

set -euo pipefail

if [[ $# -ne 1 || -z "$1" ]]; then
    echo "usage: $0 <label>" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

backup_dir="${ODDS_BACKUP_DIR:-$HOME/backups}"
mkdir -p "$backup_dir"

watch_paths="${DISK_WATCH_PATHS-}"
if [[ -z "$watch_paths" && -f .env ]]; then
    watch_paths="$(sed -n 's/^DISK_WATCH_PATHS=//p' .env | tail -n 1 | tr -d "\"'")"
fi
newest_kb="$(find "$backup_dir" -maxdepth 1 -name 'odds-*.dump' -printf '%T@ %k\n' | sort -rn | head -n 1 | cut -d' ' -f2)"
needed_kb="$(awk -v newest="${newest_kb:-0}" -v factor="${BACKUP_FREE_SPACE_FACTOR:-2}" \
    -v floor="${BACKUP_FREE_SPACE_FLOOR_GB:-5}" \
    'BEGIN { need = newest * factor; min = floor * 1048576; printf "%d", (need > min ? need : min) }')"
IFS=',' read -r -a checked <<<"$backup_dir,$watch_paths"
for path in "${checked[@]}"; do
    [[ -n "$path" ]] || continue
    free_kb="$(df -Pk "$path" | awk 'NR == 2 { print $4 }')"
    if ((free_kb < needed_kb)); then
        echo "backup-prod-db.sh: not enough free space to dump: $path has $((free_kb / 1048576)) GB free, $((needed_kb / 1048576)) GB needed" >&2
        exit 1
    fi
done

target="$backup_dir/odds-$1-$(date -u +%Y%m%dT%H%MZ).dump"
partial="$target.partial"

trap 'rm -f "$partial"' EXIT

docker compose exec -T postgres pg_dump -U postgres -Fc odds >"$partial"
docker compose exec -T postgres pg_restore --list <"$partial" >/dev/null
mv "$partial" "$target"

echo "backup-prod-db.sh: wrote $target ($(du -h "$target" | cut -f1))" >&2
echo "$target"
