"""deploy.sh against stand-in git, uv, sudo, systemctl and docker commands that log what they are
asked."""

from __future__ import annotations

import os
import pty
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).parents[2] / "deploy.sh"

SYSTEMCTL = "/usr/bin/systemctl"
RULES = "\n".join(
    f"    (root) NOPASSWD: {SYSTEMCTL} {action} {service}"
    for service in ("odds-scheduler", "odds-web")
    for action in ("restart", "stop")
)

# One script stands in for every command; it is installed under each name.
SHIM = r"""#!/usr/bin/env bash
name="$(basename "$0")"
echo "$name $*" >>"$SHIM_DIR/calls.log"
state() { cat "$SHIM_DIR/state.$1" 2>/dev/null || echo inactive; }
case "$name" in
git)
    case "$1" in
    rev-parse) cat "$SHIM_DIR/head" 2>/dev/null || echo abc1234 ;;
    pull)
        [[ -n "${FAIL_PULL:-}" ]] && exit 1
        echo def5678 >"$SHIM_DIR/head"
        # A pull that changes deploy.sh replaces it on disk while the old copy is running.
        [[ -n "${PULLED_DEPLOY:-}" ]] && cat "$PULLED_DEPLOY" >"$SHIM_DIR/repo/deploy.sh" ;;
    esac
    exit 0 ;;
uv)
    echo "${UV_ENV_FILE:-none}|$*" >>"$SHIM_DIR/uv-env.log"
    if [[ "$*" == "run alembic current" ]]; then
        echo "${ALEMBIC_CURRENT:-abc123 (head)}"
    fi
    [[ -n "${FAIL_UV:-}" && "$*" == *"$FAIL_UV"* ]] && exit 1
    exit 0 ;;
sudo)
    if [[ "$1" == "-n" ]]; then echo "$SUDO_RULES"; exit 0; fi
    # sudo <systemctl> <action> <service>
    action="$2"; service="$3"
    if [[ "$action" == "restart" && "$service" == "${FAIL_RESTART:-}" ]]; then exit 1; fi
    state=active; [[ "$action" == "stop" ]] && state=inactive
    echo "$state" >"$SHIM_DIR/state.$service"
    # Its unit is PartOf= the scheduler's.
    if [[ "$service" == odds-scheduler ]]; then echo "$state" >"$SHIM_DIR/state.odds-oddsportal"; fi
    exit 0 ;;
sleep)
    exit 0 ;;
docker)
    case "$1 $2" in
    "compose config") [[ -n "${FAIL_COMPOSE_CONFIG:-}" ]] && exit 1; echo "postgres ${WANTED_HASH:-h1}" ;;
    "compose ps") echo "${POSTGRES_CONTAINER-c0ffee}" ;;
    "compose build") [[ -n "${FAIL_COMPOSE_BUILD:-}" ]] && exit 1 ;;
    "compose up") [[ -n "${FAIL_COMPOSE_UP:-}" ]] && exit 1 ;;
    "inspect --format") [[ -n "${FAIL_INSPECT:-}" ]] && exit 1; echo "h1" ;;
    esac
    exit 0 ;;
systemctl)
    case "$1" in
    cat)
        [[ "$2" == "odds-web.service" && -n "${WEB_UNIT_MISSING:-}" ]] && exit 1
        [[ "$2" == "odds-oddsportal.service" && -n "${ODDSPORTAL_UNIT_MISSING:-}" ]] && exit 1
        exit 0 ;;
    is-active)
        if [[ "$2" == "--quiet" ]]; then [[ "$(state "$3")" == active ]]; exit $?; fi
        state "$2"; [[ "$(state "$2")" == active ]]; exit $? ;;
    show)
        service="$2"
        if [[ "$*" == *"-p Environment "* ]]; then
            [[ "$service" == odds-scheduler ]] && echo "${UNIT_ENVIRONMENT:-}"
        elif [[ "$*" == *"-p Wants "* ]]; then
            echo "${SCHEDULER_WANTS-network-online.target odds-oddsportal.service}"
        elif [[ "$*" == *NRestarts* ]]; then
            n=0; [[ "$service" == "${CRASH_LOOP:-}" ]] && n="$(cat "$SHIM_DIR/nrestarts" 2>/dev/null || echo 0)"
            if [[ "$service" == "${CRASH_LOOP:-}" ]]; then echo $((n + 1)) >"$SHIM_DIR/nrestarts"; fi
            echo "$n"
        else
            echo "@$(date +%s)"
        fi
        exit 0 ;;
    status) echo "status of $2"; exit 0 ;;
    esac ;;
esac
exit 0
"""


@pytest.fixture
def host(tmp_path: Path) -> Path:
    """A repo checkout holding deploy.sh, and a directory of stand-in commands in front of PATH."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(DEPLOY, repo / "deploy.sh")
    restore_point = repo / "scripts" / "restore-point.sh"
    restore_point.write_text(
        "#!/usr/bin/env bash\n"
        'echo "restore-point.sh $*" >>"$SHIM_DIR/calls.log"\n'
        '[[ -z "${FAIL_RESTORE_POINT:-}" ]] || exit 1\n'
        'echo "--type=name --target=$1-T --set=20261230F"\n'
    )
    restore_point.chmod(restore_point.stat().st_mode | stat.S_IXUSR)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("git", "uv", "sudo", "systemctl", "sleep", "docker"):
        shim = bin_dir / name
        shim.write_text(SHIM)
        shim.chmod(0o755)
    for service in ("odds-scheduler", "odds-oddsportal", "odds-web"):
        (tmp_path / f"state.{service}").write_text("active")
    return tmp_path


def deploy(host: Path, *, terminal: bool = False, **env: str) -> subprocess.CompletedProcess[str]:
    # The script resolves systemctl by PATH and requires the sudo rules to name that path.
    full_env = {
        "PATH": f"{host / 'bin'}:/usr/bin:/bin",
        "HOME": str(host),
        "SHIM_DIR": str(host),
        "SUDO_RULES": RULES.replace(SYSTEMCTL, str(host / "bin" / "systemctl")),
        **env,
    }
    command = ["bash", str(host / "repo" / "deploy.sh")]
    if not terminal:
        return subprocess.run(
            command,
            env=full_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    master, slave = pty.openpty()
    try:
        return subprocess.run(
            command,
            env=full_env,
            stdin=slave,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    finally:
        os.close(master)
        os.close(slave)


def calls(host: Path) -> list[str]:
    log = host / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def mutating(host: Path) -> list[str]:
    """Every call that could change the host: sudo, git other than reading the head, and
    recreating a container."""
    return [
        c
        for c in calls(host)
        if (c.split()[0] in ("sudo", "git") and "rev-parse" not in c)
        or c.startswith("docker compose up")
    ]


BUILD = "docker compose build postgres"
RECREATE = "docker compose up -d --wait postgres"


class TestPreflight:
    def test_a_missing_web_unit_exits_with_nothing_changed(self, host: Path) -> None:
        result = deploy(host, WEB_UNIT_MISSING="1")

        assert result.returncode == 1
        assert "odds-web.service is not installed" in result.stderr
        assert "nothing was changed" in result.stderr
        assert mutating(host) == []

    @pytest.mark.parametrize("missing", ["restart odds-web", "stop odds-web"])
    def test_a_missing_web_sudo_rule_exits_with_nothing_changed(
        self, host: Path, missing: str
    ) -> None:
        rules = "\n".join(
            line
            for line in RULES.replace(SYSTEMCTL, str(host / "bin" / "systemctl")).splitlines()
            if not line.endswith(missing)
        )

        result = deploy(host, SUDO_RULES=rules)

        assert result.returncode == 1
        assert "no NOPASSWD sudo rule for" in result.stderr and missing in result.stderr
        assert "nothing was changed" in result.stderr
        assert mutating(host) == ["sudo -n -l"]

    @pytest.mark.parametrize("rule_suffix", ["-other", "-other, /usr/bin/true"])
    def test_a_rule_for_a_similarly_named_service_does_not_satisfy_the_check(
        self, host: Path, rule_suffix: str
    ) -> None:
        systemctl = str(host / "bin" / "systemctl")
        rules = "\n".join(
            [
                f"    (root) NOPASSWD: {systemctl} {action} {service}"
                for service in ("odds-scheduler",)
                for action in ("restart", "stop")
            ]
            + [
                f"    (root) NOPASSWD: {systemctl} restart odds-web{rule_suffix}",
                f"    (root) NOPASSWD: {systemctl} stop odds-web{rule_suffix}",
            ]
        )

        result = deploy(host, SUDO_RULES=rules)

        assert result.returncode == 1
        assert "no NOPASSWD sudo rule for" in result.stderr and "odds-web'" in result.stderr
        assert mutating(host) == ["sudo -n -l"]

    def test_comma_separated_rules_on_one_line_are_each_honoured(self, host: Path) -> None:
        systemctl = str(host / "bin" / "systemctl")
        commands = [
            f"{systemctl} {action} {service}"
            for service in ("odds-scheduler", "odds-web")
            for action in ("restart", "stop")
        ]

        result = deploy(host, SUDO_RULES=f"    (root) NOPASSWD: {', '.join(commands)}")

        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "broken",
        [{"ODDSPORTAL_UNIT_MISSING": "1"}, {"SCHEDULER_WANTS": "network-online.target"}],
    )
    def test_a_scheduler_that_would_not_start_the_oddsportal_collector_exits_with_nothing_changed(
        self, host: Path, broken: dict[str, str]
    ) -> None:
        result = deploy(host, **broken)

        assert result.returncode == 1
        assert "odds-oddsportal.service is not installed" in result.stderr
        assert mutating(host) == []

    def test_with_a_terminal_the_sudo_rules_are_not_checked(self, host: Path) -> None:
        result = deploy(host, terminal=True, SUDO_RULES="")

        assert result.returncode == 0, result.stderr
        assert "sudo -n -l" not in calls(host)

    def test_with_a_terminal_a_missing_web_unit_still_exits_before_the_pull(
        self, host: Path
    ) -> None:
        result = deploy(host, terminal=True, WEB_UNIT_MISSING="1")

        assert result.returncode == 1
        assert "odds-web.service is not installed" in result.stderr
        assert mutating(host) == []


class TestDeploy:
    def test_restarts_the_scheduler_then_the_web_service(self, host: Path) -> None:
        result = deploy(host)

        assert result.returncode == 0, result.stderr
        restarts = [c.split()[-1] for c in calls(host) if c.startswith("sudo") and " restart " in c]
        assert restarts == ["odds-scheduler", "odds-web"]
        assert not any(" stop " in c for c in calls(host))

    def test_a_pending_migration_stops_both_services_and_makes_a_restore_point_first(
        self, host: Path
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123")

        assert result.returncode == 0, result.stderr
        log = calls(host)
        stops = [i for i, c in enumerate(log) if " stop " in c]
        assert [log[i].split()[-1] for i in stops] == ["odds-scheduler", "odds-web"]
        upgrade = next(i for i, c in enumerate(log) if c == "uv run alembic upgrade head")
        assert max(stops) < log.index("restore-point.sh pre-deploy-def5678") < upgrade

    def test_a_failed_restore_point_aborts_before_the_migration(self, host: Path) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_RESTORE_POINT="1")

        assert result.returncode != 0
        assert "uv run alembic upgrade head" not in calls(host)
        assert "FAILED with odds-scheduler odds-web STOPPED" in result.stderr
        assert "--target=" not in result.stderr

    @pytest.mark.parametrize("failing", ["alembic upgrade head", "odds_web.grants"])
    def test_a_failure_in_or_after_the_migration_names_the_restore_point(
        self, host: Path, failing: str
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_UV=failing)

        assert result.returncode != 0
        assert "--target=pre-deploy-def5678-T --set=20261230F" in result.stderr

    def test_a_failure_with_no_pending_migration_names_no_restore_point(self, host: Path) -> None:
        result = deploy(host, WANTED_HASH="h2", FAIL_UV="odds_web.grants")

        assert result.returncode != 0
        assert "--target=" not in result.stderr

    def test_applies_the_grants_then_checks_the_role_after_the_migration_and_before_any_restart(
        self, host: Path
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123")

        assert result.returncode == 0, result.stderr
        log = calls(host)
        upgrade = log.index("uv run alembic upgrade head")
        grants = log.index("uv run python -m odds_web.grants")
        check = log.index("uv run python -m odds_web.role_check")
        first_restart = next(i for i, c in enumerate(log) if " restart " in c)
        assert upgrade < grants < check < first_restart

    @pytest.mark.parametrize("failing", ["odds_web.grants", "odds_web.role_check"])
    def test_a_failed_grants_or_role_check_aborts_before_any_restart(
        self, host: Path, failing: str
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_UV=failing)

        assert result.returncode != 0
        assert not any(" restart " in c for c in calls(host))
        assert "FAILED with odds-scheduler odds-web STOPPED" in result.stderr
        assert "alembic downgrade abc123" in result.stderr
        if failing == "odds_web.grants":
            assert not any("odds_web.role_check" in c for c in calls(host))
            assert "uv run python -m odds_web.grants" not in result.stderr
        else:
            assert "uv run python -m odds_web.grants   # on the old code" in result.stderr

    def test_a_failed_role_check_without_a_migration_leaves_the_services_running(
        self, host: Path
    ) -> None:
        result = deploy(host, FAIL_UV="odds_web.role_check")

        assert result.returncode != 0
        assert not any(" restart " in c or " stop " in c for c in calls(host))
        assert (host / "state.odds-scheduler").read_text().strip() == "active"
        assert (host / "state.odds-web").read_text().strip() == "active"

    def test_a_web_restart_failure_fails_the_deploy_and_leaves_the_scheduler_running(
        self, host: Path
    ) -> None:
        result = deploy(host, FAIL_RESTART="odds-web")

        assert result.returncode == 1
        assert "systemctl restart odds-web failed" in result.stderr
        assert "odds-scheduler: active" in result.stderr
        assert "odds-web: " in result.stderr
        log = calls(host)
        assert not any(" stop odds-scheduler" in c for c in log)
        assert [c.split()[-1] for c in log if " restart " in c] == ["odds-scheduler", "odds-web"]
        assert (host / "state.odds-scheduler").read_text().strip() == "active"

    def test_a_crash_looping_web_service_fails_the_deploy_and_reports_both_states(
        self, host: Path
    ) -> None:
        result = deploy(host, CRASH_LOOP="odds-web")

        assert result.returncode == 1
        assert "odds-web restarted 1 time(s)" in result.stderr
        assert "odds-scheduler: active" in result.stderr

    def test_a_crash_looping_oddsportal_collector_fails_the_deploy(self, host: Path) -> None:
        result = deploy(host, CRASH_LOOP="odds-oddsportal")

        assert result.returncode == 1
        assert "odds-oddsportal restarted 1 time(s)" in result.stderr
        assert "odds-scheduler: active" in result.stderr

    def test_a_web_failure_after_a_migration_says_the_web_service_is_stopped(
        self, host: Path
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_RESTART="odds-web")

        assert result.returncode == 1
        assert "FAILED with odds-web STOPPED" in result.stderr
        assert "odds-scheduler STOPPED" not in result.stderr

    def test_a_web_only_failure_after_a_migration_leaves_the_scheduler_and_the_database_alone(
        self, host: Path
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_RESTART="odds-web")

        assert result.returncode == 1
        assert "odds-scheduler is running on the new code and schema" in result.stderr
        assert "journalctl -u odds-web" in result.stderr
        assert "sudo " in result.stderr and "restart odds-web" in result.stderr
        assert "alembic downgrade" not in result.stderr
        assert "git checkout" not in result.stderr
        assert (host / "state.odds-scheduler").read_text().strip() == "active"

    def test_a_scheduler_failure_after_a_migration_still_prints_the_downgrade_recovery(
        self, host: Path
    ) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_RESTART="odds-scheduler")

        assert result.returncode == 1
        assert "FAILED with odds-scheduler odds-web STOPPED" in result.stderr
        assert "alembic downgrade abc123" in result.stderr
        assert "git checkout abc1234" in result.stderr

    def test_a_scheduler_restart_failure_never_restarts_the_web_service(self, host: Path) -> None:
        result = deploy(host, FAIL_RESTART="odds-scheduler")

        assert result.returncode == 1
        assert [c.split()[-1] for c in calls(host) if " restart " in c] == ["odds-scheduler"]


class TestScheduleProfile:
    @staticmethod
    def env_file_of(host: Path, command: str) -> str:
        log = (host / "uv-env.log").read_text().splitlines()
        return next(line.split("|")[0] for line in log if line.split("|")[1] == command)

    @pytest.mark.parametrize(
        ("unit_environment", "expected"),
        [
            ("", "none"),
            ("LANG=C", "none"),
            ("LANG=C UV_ENV_FILE=schedules/production.env TZ=UTC", "schedules/production.env"),
            (
                'LANG=C "UV_ENV_FILE=schedules/a.env schedules/b.env"',
                "schedules/a.env schedules/b.env",
            ),
        ],
    )
    def test_smoke_and_the_job_listing_use_the_scheduler_units_profile(
        self, host: Path, unit_environment: str, expected: str
    ) -> None:
        result = deploy(host, UNIT_ENVIRONMENT=unit_environment)

        assert result.returncode == 0, result.stderr
        assert self.env_file_of(host, "run odds scheduler smoke") == expected
        assert self.env_file_of(host, "run odds scheduler list-jobs") == expected

    def test_a_profile_exported_in_the_calling_shell_is_not_used(self, host: Path) -> None:
        result = deploy(host, UV_ENV_FILE="schedules/production.env")

        assert result.returncode == 0, result.stderr
        assert self.env_file_of(host, "run odds scheduler smoke") == "none"


class TestPostgresDefinition:
    def test_an_unchanged_definition_leaves_postgres_and_the_services_alone(
        self, host: Path
    ) -> None:
        result = deploy(host)

        assert result.returncode == 0, result.stderr
        assert BUILD not in calls(host)
        assert RECREATE not in calls(host)
        assert not any(" stop " in c for c in calls(host))

    @pytest.mark.parametrize(
        "env", [{"WANTED_HASH": "h2"}, {"POSTGRES_CONTAINER": ""}], ids=["changed", "no-container"]
    )
    def test_a_changed_or_missing_container_is_recreated_with_both_services_stopped(
        self, host: Path, env: dict[str, str]
    ) -> None:
        result = deploy(host, **env)

        assert result.returncode == 0, result.stderr
        log = calls(host)
        stops = [i for i, c in enumerate(log) if " stop " in c]
        assert [log[i].split()[-1] for i in stops] == ["odds-scheduler", "odds-web"]
        recreate = log.index(RECREATE)
        assert log.index(BUILD) < min(stops)
        assert max(stops) < recreate < log.index("uv run alembic current")
        assert recreate < log.index("uv run python -m odds_web.role_check")
        assert [c.split()[-1] for c in log if " restart " in c] == ["odds-scheduler", "odds-web"]
        assert not any(c.startswith("restore-point.sh") for c in log)

    def test_a_recreate_and_a_pending_migration_stop_each_service_once(self, host: Path) -> None:
        result = deploy(host, WANTED_HASH="h2", ALEMBIC_CURRENT="abc123")

        assert result.returncode == 0, result.stderr
        log = calls(host)
        assert [c.split()[-1] for c in log if " stop " in c] == ["odds-scheduler", "odds-web"]
        assert log.index(RECREATE) < log.index("restore-point.sh pre-deploy-def5678")

    def test_a_failed_recreate_reports_both_services_stopped_and_the_old_definition(
        self, host: Path
    ) -> None:
        result = deploy(host, WANTED_HASH="h2", FAIL_COMPOSE_UP="1")

        assert result.returncode != 0
        assert "FAILED with odds-scheduler odds-web STOPPED" in result.stderr
        assert "docker compose up -d --wait postgres   # on the old code" in result.stderr
        assert "alembic downgrade" not in result.stderr
        assert not any("alembic" in c or " restart " in c for c in calls(host))

    def test_a_failed_image_build_exits_with_no_service_stopped(self, host: Path) -> None:
        result = deploy(host, WANTED_HASH="h2", FAIL_COMPOSE_BUILD="1")

        assert result.returncode == 1
        assert "no service was stopped" in result.stderr
        assert not any(" stop " in c for c in calls(host))
        assert RECREATE not in calls(host)

    @pytest.mark.parametrize("failing", ["FAIL_COMPOSE_CONFIG", "FAIL_INSPECT"])
    def test_a_failed_compose_read_exits_with_no_service_stopped(
        self, host: Path, failing: str
    ) -> None:
        result = deploy(host, **{failing: "1"})

        assert result.returncode == 1
        assert "no service was stopped" in result.stderr
        assert not any(" stop " in c for c in calls(host))
        assert RECREATE not in calls(host)


class TestReexecAfterPull:
    @staticmethod
    def pulled_copy(host: Path) -> str:
        """A deploy.sh that logs when it starts, standing in for a pull that changed the script."""
        text = DEPLOY.read_text()
        marker = 'echo "pulled copy started" >>"$SHIM_DIR/calls.log"\n'
        script = text.replace("set -euo pipefail\n", "set -euo pipefail\n" + marker, 1)
        assert script != text
        path = host / "pulled-deploy.sh"
        path.write_text(script)
        return str(path)

    def test_a_pull_that_changes_the_script_runs_the_pulled_copy_from_the_top(
        self, host: Path
    ) -> None:
        result = deploy(host, PULLED_DEPLOY=self.pulled_copy(host))

        assert result.returncode == 0, result.stderr
        assert calls(host).count("pulled copy started") == 1
        assert "==> deploy complete" in result.stdout

    def test_the_pull_runs_once_and_before_the_dependencies_sync(self, host: Path) -> None:
        result = deploy(host)

        assert result.returncode == 0, result.stderr
        log = calls(host)
        assert log.count("git pull --ff-only") == 1
        assert log.index("git pull --ff-only") < log.index("uv sync")
        assert result.stdout.count("==> git pull") == 1
        assert result.stdout.count("==> re-executing the pulled deploy.sh") == 1
        assert result.stdout.index("==> git pull") < result.stdout.index("==> re-executing")

    def test_a_run_already_re_executed_does_not_pull_again(self, host: Path) -> None:
        result = deploy(
            host,
            ODDS_DEPLOY_REEXEC="1",
            ODDS_DEPLOY_PREVIOUS_HEAD="abc1234",
            ODDS_DEPLOY_STARTED_AT="0",
        )

        assert result.returncode == 0, result.stderr
        assert "git pull --ff-only" not in calls(host)

    def test_a_failed_pull_exits_before_the_re_exec_and_the_sync(self, host: Path) -> None:
        result = deploy(host, FAIL_PULL="1")

        assert result.returncode != 0
        assert "re-executing" not in result.stdout
        assert not any(c.startswith("uv ") for c in calls(host))

    def test_the_re_executed_run_reports_the_head_from_before_the_pull(self, host: Path) -> None:
        result = deploy(host, ALEMBIC_CURRENT="abc123", FAIL_RESTART="odds-scheduler")

        assert result.returncode == 1
        assert "git checkout abc1234" in result.stderr
        assert "git checkout def5678" not in result.stderr
        assert "restore-point.sh pre-deploy-def5678" in calls(host)

    def test_a_preflight_failure_after_the_re_exec_says_the_checkout_is_already_pulled(
        self, host: Path
    ) -> None:
        result = deploy(
            host,
            WEB_UNIT_MISSING="1",
            ODDS_DEPLOY_REEXEC="1",
            ODDS_DEPLOY_PREVIOUS_HEAD="abc1234",
            ODDS_DEPLOY_STARTED_AT="0",
        )

        assert result.returncode == 1
        assert "the checkout is already pulled but no service was touched" in result.stderr
        assert "nothing was changed" not in result.stderr
