#!/usr/bin/env bash
# Marks a point production can be restored to, before anything writes to it.
#
# Usage (repo root, on the production host):
#   ./scripts/restore-point.sh <label>
#
# Creates the named restore point <label>-<UTC timestamp> in the compose `postgres` service and
# proves it can be restored to: a pgBackRest backup of the server's current timeline exists, and
# the WAL holding the restore point is in the object store. Prints on stdout the options that make
# `pgbackrest restore` and scripts/restore-check.sh go back to it, and exits non-zero if any step
# fails. The label names what is about to write, e.g. pre-712 for a PR's data fix or
# pre-deploy-<sha>.
#
# deploy.sh runs this before every pending migration. Run it by hand before any other write to
# production (data fixes, backfills, manual SQL).

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[A-Za-z0-9._-]{1,45}$ ]]; then
    echo "usage: $0 <label>   (1 to 45 letters, digits, '.', '_' or '-')" >&2
    exit 2
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# exec would otherwise read this script's stdin.
postgres() { docker compose exec -T -u postgres postgres "$@" </dev/null; }
sql() { postgres psql -U postgres -d odds -v ON_ERROR_STOP=1 -Atc "$1"; }
backrest() { postgres pgbackrest --stanza=odds --log-level-console=warn "$@"; }

# The first 8 hex digits of a WAL file name. A restore starts a new timeline, and a backup taken
# before that may lie past the fork, where a restore of the new timeline cannot start from it.
timeline="$(sql "select left(pg_walfile_name(pg_current_wal_lsn()), 8)")"

info="$(backrest info --output=json)"
if ! backup="$(python3 -c '
import json, sys

timeline = sys.argv[1]
stanzas = json.load(sys.stdin)
usable = [b for stanza in stanzas for b in stanza["backup"] if not b.get("error")]
current = [b["label"] for b in usable if b["archive"]["stop"].startswith(timeline)]
if usable and not current:
    sys.exit(f"every backup predates the last restore (timeline {timeline}): take a new one first")
if not usable:
    states = [s for stanza in stanzas for s in (stanza, *stanza.get("repo", []))]
    sys.exit("pgbackrest info: " + "; ".join(dict.fromkeys(s["status"]["message"] for s in states)))
print(current[-1])
' "$timeline" <<<"$info")"; then
    echo "restore-point.sh: found no backup to restore from; no restore point was created" >&2
    exit 1
fi

name="$1-$(date -u +%Y%m%dT%H%M%SZ)"
wal="$(sql "select pg_walfile_name(pg_create_restore_point('$name'))")"

# check closes the current WAL segment and waits for it to be stored. Fetching the restore
# point's own segment proves that one is there too, when a busy database has moved past it.
backrest check >&2
postgres sh -c "pgbackrest --stanza=odds --log-level-console=warn --no-archive-async \
    archive-get '$wal' /tmp/restore-point-wal && rm /tmp/restore-point-wal" >&2

echo "restore-point.sh: created $name; to go back to it, restore with:" >&2
echo "--type=name --target=$name --target-timeline=$((16#$timeline)) --target-action=promote --set=$backup"
