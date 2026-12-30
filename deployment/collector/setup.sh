#!/usr/bin/env bash
# Sets up the collector on its VM, or moves it to another commit. Rerunning it is safe.
#
# Usage (as root, with /opt/odds cloned and the commit fetched): setup.sh <commit>
#
# scripts/collector.py runs a copy taken from the commit, so the script never changes under
# itself. Whatever can fail without the scheduler stopped is done before it stops.

set -euo pipefail

COMPOSE_VERSION=v5.8.1
COMPOSE_SHA256=cf2713394ca63900da5d00e0be12045634cea93a504e1ab2f2ae24eed7f2d359
UV_VERSION=0.12.22
# jpype1 must have a wheel for this version: the VM has no compiler.
PYTHON_VERSION=3.13

# An interrupted `up` leaves this running on the VM, so a second one must not start beside it.
exec 9>/run/odds-collector.lock
# An hourly dump holds it too, but only briefly.
if ! flock -w 120 9; then
    echo "setup.sh: another setup or dump is still running on the VM; try again when it ends" >&2
    exit 1
fi
export COLLECTOR_LOCKED=1

commit="$1"
repo=/opt/odds
here="$repo/deployment/collector"
state=/var/lib/odds-collector
log=/var/log/odds-collector-setup.log
cd "$repo"
export PATH="/usr/local/bin:$PATH" AWS_DEFAULT_REGION=eu-west-2 UV_NO_SYNC=1
mkdir -p "$state"

# SSM returns only the start of the output, so the detail goes to a log and a failure prints its end.
exec 3>&1 4>&2 >"$log" 2>&1
say() { echo "$*" | tee /dev/fd/3; }

as_odds() { runuser -u odds -- env HOME=/home/odds PATH="$PATH" "$@"; }
checkout() {
    as_odds git checkout --quiet --detach "$1"
    as_odds env -u UV_NO_SYNC uv sync --frozen --no-dev --quiet --python "$PYTHON_VERSION"
}
postgres() { docker compose exec -T postgres psql -U postgres -d odds -v ON_ERROR_STOP=1 -Atc "$1"; }

# The commit whose code matches the database, while there is one.
previous=""
[[ ! -f "$state/commit" ]] || previous="$(<"$state/commit")"
stopped=0
on_exit() {
    local status=$?
    (( status == 0 )) && return
    set +e
    { echo "setup.sh failed; the end of $log:"; tail -c 4000 "$log"; } >&4
    if (( stopped == 0 )); then
        echo "The scheduler was not touched: $(systemctl is-active odds-collector)." >&4
    elif [[ -n "$previous" ]] && checkout "$previous" && "$here/start.sh"; then
        echo "Collection was resumed on the previous commit, ${previous:0:12}." >&4
    else
        echo "COLLECTION IS STOPPED. Fix the cause and run \`up\` again." >&4
    fi
}
trap on_exit EXIT

say "==> packages"
# libgomp is XGBoost's OpenMP runtime.
dnf install -y -q docker libgomp
systemctl enable --now docker
usermod -aG docker odds
plugin=/usr/local/lib/docker/cli-plugins/docker-compose
if ! docker compose version | grep -qF "$COMPOSE_VERSION"; then
    mkdir -p "$(dirname "$plugin")"
    curl -fsSL -o "$plugin.new" \
        "https://github.com/docker/compose/releases/download/$COMPOSE_VERSION/docker-compose-linux-x86_64"
    echo "$COMPOSE_SHA256  $plugin.new" | sha256sum --check --quiet
    chmod 755 "$plugin.new"
    mv "$plugin.new" "$plugin"
fi
if ! uv --version | grep -qF "$UV_VERSION"; then
    curl -fsSL "https://astral.sh/uv/$UV_VERSION/install.sh" \
        | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi
# The image has no swap, and a brief peak would otherwise kill Postgres or the scheduler.
if ! grep -q '^/swapfile ' /etc/fstab; then
    dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    echo "/swapfile none swap defaults 0 0" >>/etc/fstab
fi

say "==> secrets"
# put_secret <parameter> <file>: write a parameter's value, readable by the service user only.
put_secret() {
    local value
    value="$(aws ssm get-parameter --name "/odds-collector/$1" --with-decryption \
        --query Parameter.Value --output text)"
    install -o odds -g odds -m 600 /dev/null "$2"
    printf '%s\n' "$value" >"$2"
}
install -d -o odds -g odds -m 700 .betfair
old_env="$(cat .env 2>/dev/null || true)"
put_secret env .env
if [[ "$(<.env)" != "$old_env" ]]; then
    # Jobs that failed for want of a key may have booked their next run a day away.
    touch "$state/restart-jobs"
fi
put_secret betfair-cert .betfair/client.crt
put_secret betfair-key .betfair/client.key

if systemctl cat odds-collector >/dev/null; then
    say "==> stopping the scheduler to change the commit"
    stopped=1
    systemctl stop odds-collector
fi

say "==> database"
as_odds docker compose up -d --wait postgres
if [[ -n "$(postgres "select to_regclass('alembic_version')")" ]]; then
    "$here/dump.sh" pre-upgrade
fi

say "==> code at ${commit:0:12}"
checkout "$commit"
# The commit may define Postgres differently.
as_odds docker compose up -d --wait postgres
install -m 644 "$here"/odds-collector{.service,-dump.service,-dump.timer,-dump-alert.service} \
    "$here/odds-oddsportal.service" /etc/systemd/system/
systemctl daemon-reload
# The unit is the one place that names the schedule profiles.
UV_ENV_FILE="$(systemctl show odds-collector -p Environment --value | sed -nE 's/.*"UV_ENV_FILE=([^"]*)".*/\1/p')"
export UV_ENV_FILE
# Until the new commit is recorded, neither a rollback nor a reboot may start the scheduler.
stopped=1
previous=""
rm -f "$state/commit"
systemctl disable --quiet odds-collector
as_odds uv run alembic upgrade head

say "==> game schedules"
# The crons create most leagues' events. Without events the collectors book their next look up to
# a day away, so seed them before the scheduler starts.
as_odds uv run python deployment/collector/cron_jobs.py >"$state/cron-jobs"
unseeded=()
while read -r job; do
    for attempt in 1 2 3; do
        as_odds uv run odds scheduler run-once "$job" </dev/null && continue 2
        (( attempt == 3 )) || sleep 20
    done
    unseeded+=("$job")
done <"$state/cron-jobs"
if (( ${#unseeded[@]} > 0 )); then
    # Jobs started without events book far-off runs too, so the next clean setup drops them.
    touch "$state/restart-jobs"
elif [[ -f "$state/restart-jobs" ]]; then
    # Without a booked run, every job runs as soon as the scheduler starts.
    if [[ -n "$(postgres "select to_regclass('schedules')")" ]]; then
        postgres "delete from schedules"
    fi
    rm "$state/restart-jobs"
fi

say "==> scheduler"
echo "$commit" >"$state/commit"
"$here/start.sh"
systemctl enable --quiet --now odds-collector-dump.timer
say "collector running ${commit:0:12}"
if (( ${#unseeded[@]} > 0 )); then
    say "WARNING: these jobs failed, so their leagues may collect nothing for up to a day: ${unseeded[*]}"
    say "WARNING: run \`up\` again to retry them. The log is $log."
fi
