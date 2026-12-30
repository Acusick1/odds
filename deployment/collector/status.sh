#!/usr/bin/env bash
# Prints what the collector is running and the latest snapshot of each source, on the VM as root.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH="/usr/local/bin:$PATH" COLUMNS=120

echo "commit     $(git -c safe.directory="$PWD" log -1 --format='%h %s')"
echo "scheduler  $(systemctl is-active odds-collector || true), restarts $(systemctl show odds-collector -p NRestarts --value)"
echo "oddsportal $(systemctl is-active odds-oddsportal || true), restarts $(systemctl show odds-oddsportal -p NRestarts --value)"
echo "memory     $(free -m | awk '/^Mem/ {print $3 " of " $2 " MB used"} /^Swap/ {print ", swap " $3 " MB"}' | tr -d '\n')"
echo "disk       $(df -h --output=pcent / | tail -1 | tr -d ' ') used"
last_dump=/var/lib/odds-collector/last-dump
if [[ -f "$last_dump" ]]; then
    echo "good dump  $(( ($(date +%s) - $(stat -c %Y "$last_dump")) / 60 )) minutes ago, $(<"$last_dump")"
else
    echo "good dump  none yet"
fi

echo
echo "Latest snapshots (UTC)"
docker compose exec -T postgres psql -U postgres -d odds -P footer=off -c "
    set time zone 'UTC'" -c "
    select s.source, e.sport_key as league, count(*) as snapshots,
           date_trunc('second', max(s.created_at)) as latest
    from odds_snapshots s join events e on e.id = s.event_id
    group by 1, 2 order by 1, 2" | grep -v '^SET$'

odds() {
    runuser -u odds -- env HOME=/home/odds PATH="$PATH" COLUMNS="$COLUMNS" UV_NO_SYNC=1 \
        LOG_LEVEL=ERROR uv run odds "$@"
}

echo "Candidate decisions with OddsPortal inputs, and OddsPortal's answers"
odds scrape coverage --days 3

echo "Scheduled jobs"
odds scheduler list-jobs
