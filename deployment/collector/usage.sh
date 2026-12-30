#!/usr/bin/env bash
# Stores the VM's CPU, memory and swap history in S3 as text, to size the next collector from.
#
# Usage (on the VM as root): usage.sh
#
# sysstat, which the image ships and runs, samples every 10 minutes into one file a day.

set -euo pipefail

export AWS_DEFAULT_REGION=eu-west-2 LC_ALL=C
history="${ODDS_COLLECTOR_SA_DIR:-/var/log/sa}"

work="$(mktemp -d /var/tmp/odds-usage.XXXXXX)"
trap 'rm -rf "$work"' EXIT

# The names hold only the day of the month, so sort by age.
mapfile -t days < <(find "$history" -name 'sa[0-9]*' -printf '%T@ %p\n' | sort -n | cut -d' ' -f2-)
if (( ${#days[@]} == 0 )); then
    echo "usage.sh: no history in $history" >&2
    exit 1
fi
for day in "${days[@]}"; do
    # A file damaged by a crash must not lose the other days.
    sar -u -r -S -f "$day" || echo "usage.sh: could not read all of $day" >&2
done >"$work/usage.txt"
if [[ ! -s "$work/usage.txt" ]]; then
    echo "usage.sh: no day could be read" >&2
    exit 1
fi

account="$(aws sts get-caller-identity --query Account --output text)"
target="s3://odds-collector-dumps-$account/usage/$(date -u +%Y%m%dT%H%M%SZ).txt"
aws s3 cp --only-show-errors "$work/usage.txt" "$target"
echo "Usage history: $target"
