#!/usr/bin/env bash
# Starts the collector's scheduler, on the VM as root, and checks that it stays up.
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
restarts() { systemctl show odds-collector -p NRestarts --value; }
# The count can hold earlier crashes the scheduler recovered from; only a new one matters.
before="$(restarts)"
sleep 20
if ! systemctl is-active --quiet odds-collector || [[ "$(restarts)" != "$before" ]]; then
    systemctl stop odds-collector
    echo "start.sh: odds-collector did not stay up" >&2
    journalctl -u odds-collector -n 20 --no-pager -o cat >&2
    exit 1
fi
