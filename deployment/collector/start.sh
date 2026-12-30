#!/usr/bin/env bash
# Starts the collector's scheduler, which starts the OddsPortal collector, on the VM as root, and
# checks that both stay up.
#
# It refuses while no commit is recorded: setup.sh drops the record before it migrates, so without
# one the code and the database schema may not match.

set -euo pipefail

# setup.sh and the final dump hold the lock themselves when they call this.
if [[ -z "${COLLECTOR_LOCKED:-}" ]]; then
    exec 9>/run/odds-collector.lock
    if ! flock -w 120 9; then
        echo "start.sh: a setup or dump is still running on the VM" >&2
        exit 1
    fi
fi

if [[ ! -f /var/lib/odds-collector/commit ]]; then
    echo "start.sh: the last setup did not finish; run \`up\` again" >&2
    exit 1
fi

systemctl enable --quiet odds-collector
systemctl start odds-collector
restarts() { systemctl show "$1" -p NRestarts --value; }
services=(odds-collector odds-oddsportal)
# The count can hold earlier crashes a service recovered from; only a new one matters.
declare -A before
for service in "${services[@]}"; do before[$service]="$(restarts "$service")"; done
sleep 20
for service in "${services[@]}"; do
    if ! systemctl is-active --quiet "$service" || [[ "$(restarts "$service")" != "${before[$service]}" ]]; then
        systemctl stop odds-collector
        echo "start.sh: $service did not stay up" >&2
        journalctl -u "$service" -n 20 --no-pager -o cat >&2
        exit 1
    fi
done
