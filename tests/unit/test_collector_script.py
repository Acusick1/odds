"""scripts/collector.py against stand-in aws, terraform and git commands that log what they are
asked and keep the state of one VM, its parameters and its bucket."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.collector import FINAL_DUMP_SCRIPT

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "collector.py"
COMMIT = "a" * 40
DUMP_KEY = "dumps/20300101T000000Z-final-aaaaaaaaaaaa.dump"

SECRET_VALUES = {
    "ODDS_API_KEYS": "epl-secret,nba-secret",
    "BETFAIR_USERNAME": "user-secret",
    "BETFAIR_PASSWORD": "pa'ss\\word-secret",
    "BETFAIR_APP_KEY": "app-secret",
    "COLLECTOR_DISCORD_WEBHOOK_URL": "https://discord.example/webhook-secret",
    "COLLECTOR_DEAD_MANS_SWITCH_URL": "https://ping.example/ping-secret",
}
VM_NAMES = {
    "COLLECTOR_DISCORD_WEBHOOK_URL": "DISCORD_WEBHOOK_URL",
    "COLLECTOR_DEAD_MANS_SWITCH_URL": "DEAD_MANS_SWITCH_URL",
}

STAND_IN = """#!{python}
import json, os, sys, time
from pathlib import Path

root = Path(os.environ["STAND_IN_DIR"])
name = Path(sys.argv[0]).name
args = sys.argv[1:]
with (root / "calls.log").open("a") as log:
    log.write(json.dumps([name, *args]) + "\\n")
if any(word in " ".join([name, *args]) for word in os.environ.get("FAIL", "").split("|") if word):
    sys.exit("stand-in failure")


def flag(option):
    return args[args.index(option) + 1]


def finish(value=None):
    if value is not None:
        print(json.dumps(value))
    sys.exit(0)


vm = root / "vm"
if name == "git":
    if "rev-parse" in args:
        print("{commit}")
    elif "branch" in args:
        print(os.environ.get("REMOTE_BRANCHES", "  origin/main"))
    sys.exit(0)

if name == "terraform":
    directory = args[0].rsplit("/", 1)[-1]
    if args[1] == "plan":
        out = next(a for a in args if a.startswith("-out=")).removeprefix("-out=")
        Path(out).write_text("destroy" if "-destroy" in args else "create")
    elif args[1] == "show":
        actions = os.environ.get("VM_ACTIONS", "create").split(",")
        finish({{"resource_changes": [{{"type": "aws_instance", "change": {{"actions": actions}}}}]}})
    elif args[1] == "apply" and "SLOW_APPLY" in os.environ:
        try:
            (root / "applying").touch()
            time.sleep(30)
        except KeyboardInterrupt:
            time.sleep(1)
            (root / "state-saved").touch()
        sys.exit(1)
    elif args[1] == "apply" and directory == "vm":
        if Path(args[-1]).read_text() == "destroy":
            vm.unlink(missing_ok=True)
        else:
            vm.touch()
    sys.exit(0)

operation = args[5]
if operation == "get-caller-identity":
    finish({{"Account": "123456789012"}})
if operation == "describe-instances":
    instances = [{{"InstanceId": "i-1"}}] if vm.exists() else []
    finish({{"Reservations": [{{"Instances": instances}}] if instances else []}})
if operation == "describe-instance-information":
    ping = os.environ.get("PING", "Online")
    finish({{"InstanceInformationList": [{{"PingStatus": ping}}]}})
if operation == "put-parameter":
    request = json.loads(Path(flag("--cli-input-json").removeprefix("file://")).read_text())
    stored = root / "parameters.json"
    parameters = json.loads(stored.read_text()) if stored.exists() else {{}}
    parameters[request["Name"]] = request
    stored.write_text(json.dumps(parameters))
    finish({{"Version": 1}})
if operation == "delete-parameters":
    (root / "parameters.json").unlink(missing_ok=True)
    finish({{}})
if operation == "send-command":
    commands = json.loads(flag("--cli-input-json"))["Parameters"]["commands"]
    with (root / "vm-script").open("a") as script:
        script.write("\\n".join(commands) + "\\n")
    finish({{"Command": {{"CommandId": "c-1"}}}})
status = os.environ.get("VM_STATUS", "Success")
if operation == "list-command-invocations":
    finish({{"CommandInvocations": [{{"Status": status}}]}})
if operation == "get-command-invocation":
    output = os.environ.get("VM_OUTPUT", "DUMP_KEY={dump_key}\\n")
    finish({{"Status": status, "StandardOutputContent": output, "StandardErrorContent": "vm error"}})
if operation == "list-objects-v2":
    size = int(os.environ.get("DUMP_SIZE", "10"))
    dump = {{"Key": "{dump_key}", "Size": size, "LastModified": "2030-01-01"}}
    finish({{"Contents": [dump]}} if size >= 0 else {{}})
sys.exit(f"unexpected call: {{name}} {{args}}")
"""


@pytest.fixture
def host(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("aws", "terraform", "git"):
        stand_in = bin_dir / name
        stand_in.write_text(
            STAND_IN.format(python=sys.executable, commit=COMMIT, dump_key=DUMP_KEY)
        )
        stand_in.chmod(0o755)
    (tmp_path / "client.crt").write_text("cert-secret")
    (tmp_path / "client.key").write_text("key-secret")
    write_env(tmp_path, SECRET_VALUES)
    return tmp_path


def write_env(host: Path, settings: dict[str, str]) -> None:
    lines = [
        "{}='{}'".format(name, value.replace("\\", "\\\\").replace("'", "\\'"))
        for name, value in settings.items()
    ]
    lines += ["BETFAIR_CERT_FILE=client.crt", "BETFAIR_CERT_KEY=client.key"]
    (host / ".env").write_text("\n".join(lines) + "\n")


def collector(
    host: Path, *arguments: str, answer: str = "yes", **env: str
) -> subprocess.CompletedProcess[str]:
    if arguments[0] == "up":
        arguments = (*arguments, "--env-file", str(host / ".env"))
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        env={"PATH": str(host / "bin"), "HOME": str(host), "STAND_IN_DIR": str(host), **env},
        input=f"{answer}\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def calls(host: Path) -> list[list[str]]:
    log = host / "calls.log"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def changes(host: Path) -> list[str]:
    """Every call that changes something, in order."""
    made = []
    for name, *arguments in calls(host):
        if name == "terraform" and arguments[1] == "apply":
            made.append(f"apply {arguments[0].rsplit('/', 1)[-1]}")
        elif name == "aws" and arguments[5] in (
            "put-parameter",
            "delete-parameters",
            "send-command",
        ):
            made.append(arguments[5])
    return made


SET_UP = ["apply storage", *["put-parameter"] * 3, "apply vm", "send-command"]


class TestUp:
    def test_creates_the_bucket_secrets_and_vm_then_sets_it_up_at_the_commit(
        self, host: Path
    ) -> None:
        result = collector(host, "up")

        assert result.returncode == 0, result.stderr
        assert changes(host) == SET_UP
        assert COMMIT in (host / "vm-script").read_text()

    def test_the_vm_env_file_loads_with_the_operators_secrets(self, host: Path) -> None:
        from dotenv import dotenv_values

        collector(host, "up")

        parameters = json.loads((host / "parameters.json").read_text())
        (host / "vm.env").write_text(parameters["/odds-collector/env"]["Value"])
        settings = dotenv_values(host / "vm.env")
        assert {name: settings[VM_NAMES.get(name, name)] for name in SECRET_VALUES} == SECRET_VALUES
        assert settings["ALERT_ENABLED"] == "true"
        assert parameters["/odds-collector/betfair-cert"]["Value"] == "cert-secret"
        assert parameters["/odds-collector/betfair-key"]["Value"] == "key-secret"
        assert {p["Type"] for p in parameters.values()} == {"SecureString"}

    def test_no_secret_reaches_the_output_or_a_command_line(self, host: Path) -> None:
        result = collector(host, "up")

        assert "-secret" not in result.stdout + result.stderr
        assert "-secret" not in (host / "calls.log").read_text()

    @pytest.mark.parametrize("name", [name for name in SECRET_VALUES if name != "ODDS_API_KEYS"])
    def test_a_missing_setting_stops_it_before_any_change(self, host: Path, name: str) -> None:
        write_env(host, {key: value for key, value in SECRET_VALUES.items() if key != name})

        result = collector(host, "up")

        assert result.returncode == 1
        assert f"{name} is not set" in result.stderr
        assert changes(host) == []

    def test_no_odds_api_key_stops_it(self, host: Path) -> None:
        write_env(host, {k: v for k, v in SECRET_VALUES.items() if k != "ODDS_API_KEYS"})

        result = collector(host, "up")

        assert result.returncode == 1
        assert "neither ODDS_API_KEYS nor ODDS_API_KEY is set" in result.stderr
        assert changes(host) == []

    @pytest.mark.parametrize("name", ["ODDS_API_KEYS", "ODDS_API_KEY"])
    def test_a_single_odds_api_key_is_used_with_a_warning_about_the_nba(
        self, host: Path, name: str
    ) -> None:
        settings = {k: v for k, v in SECRET_VALUES.items() if k != "ODDS_API_KEYS"}
        write_env(host, settings | {name: "epl-secret"})

        result = collector(host, "up")

        assert result.returncode == 0, result.stderr
        assert "fetch-odds-nba will fail" in result.stdout
        parameters = json.loads((host / "parameters.json").read_text())
        assert "ODDS_API_KEYS='epl-secret'" in parameters["/odds-collector/env"]["Value"]

    def test_both_odds_api_keys_give_no_warning(self, host: Path) -> None:
        assert "WARNING" not in collector(host, "up").stdout

    def test_a_missing_certificate_stops_it(self, host: Path) -> None:
        (host / "client.key").unlink()

        result = collector(host, "up")

        assert result.returncode == 1
        assert "BETFAIR_CERT_KEY" in result.stderr
        assert changes(host) == []

    def test_a_missing_tool_stops_it(self, host: Path) -> None:
        (host / "bin" / "terraform").unlink()

        result = collector(host, "up")

        assert result.returncode == 1
        assert "not on PATH: terraform" in result.stderr
        assert changes(host) == []

    def test_a_commit_that_is_not_pushed_stops_it(self, host: Path) -> None:
        result = collector(host, "up", REMOTE_BRANCHES="")

        assert result.returncode == 1
        assert "push it first" in result.stderr
        assert changes(host) == []

    def test_missing_aws_credentials_stop_it(self, host: Path) -> None:
        result = collector(host, "up", FAIL="get-caller-identity")

        assert result.returncode == 1
        assert changes(host) == []

    @pytest.mark.parametrize("answer", ["", "no", "y"])
    def test_anything_but_yes_changes_nothing(self, host: Path, answer: str) -> None:
        result = collector(host, "up", answer=answer)

        assert result.returncode == 1
        assert changes(host) == []

    @pytest.mark.parametrize("actions", ["delete,create", "create,delete", "delete"])
    def test_a_plan_that_would_replace_the_vm_is_refused(self, host: Path, actions: str) -> None:
        result = collector(host, "up", VM_ACTIONS=actions)

        assert result.returncode == 1
        assert "lose its database" in result.stderr
        assert changes(host) == []

    @pytest.mark.parametrize("failure", ["apply|", "put-parameter", "send-command"])
    def test_a_rerun_after_a_failure_finishes_the_job(self, host: Path, failure: str) -> None:
        assert collector(host, "up", FAIL=failure).returncode == 1
        (host / "calls.log").unlink()

        result = collector(host, "up")

        assert result.returncode == 0, result.stderr
        assert changes(host) == SET_UP

    def test_a_failed_setup_shows_the_vms_error(self, host: Path) -> None:
        result = collector(host, "up", VM_STATUS="Failed")

        assert result.returncode == 1
        assert "vm error" in result.stderr


class TestPlan:
    def test_shows_both_plans_without_secrets_or_changes(self, host: Path) -> None:
        (host / ".env").unlink()

        result = collector(host, "plan")

        assert result.returncode == 0, result.stderr
        planned = [
            c[1].rsplit("/", 1)[-1] for c in calls(host) if c[0] == "terraform" and c[2] == "plan"
        ]
        assert planned == ["storage", "vm"]
        assert changes(host) == []


class TestStatus:
    def test_reports_the_vm_and_the_latest_dump(self, host: Path) -> None:
        (host / "vm").touch()

        result = collector(host, "status", VM_OUTPUT="scheduler  active")

        assert result.returncode == 0, result.stderr
        assert "i-1, online" in result.stdout
        assert "scheduler  active" in result.stdout
        assert DUMP_KEY in result.stdout

    def test_reports_no_vm_and_no_bucket(self, host: Path) -> None:
        result = collector(host, "status", DUMP_SIZE="-1")

        assert result.returncode == 0, result.stderr
        assert "VM         none" in result.stdout
        assert "Latest dump none" in result.stdout

    def test_a_failure_on_the_vm_still_shows_the_latest_dump(self, host: Path) -> None:
        (host / "vm").touch()

        result = collector(host, "status", VM_STATUS="Failed")

        assert result.returncode == 1
        assert DUMP_KEY in result.stdout
        assert "vm error" in result.stderr

    def test_reports_an_unreachable_vm(self, host: Path) -> None:
        (host / "vm").touch()

        result = collector(host, "status", PING="ConnectionLost")

        assert result.returncode == 0, result.stderr
        assert "NOT REACHABLE" in result.stdout


class TestDown:
    @pytest.fixture(autouse=True)
    def running_vm(self, host: Path) -> None:
        (host / "vm").touch()

    def test_dumps_before_destroying_and_then_deletes_the_secrets(self, host: Path) -> None:
        result = collector(host, "down")

        assert result.returncode == 0, result.stderr
        assert changes(host) == ["send-command", "apply vm", "delete-parameters"]
        assert not (host / "vm").exists()
        assert DUMP_KEY in result.stdout

    def test_the_vm_stops_collecting_before_it_dumps(self, host: Path) -> None:
        collector(host, "down")

        script = (host / "vm-script").read_text()
        assert script.index("systemctl stop odds-collector") < script.index("dump.sh final")

    @pytest.mark.parametrize(
        "broken",
        [
            {"VM_STATUS": "Failed"},
            {"VM_STATUS": "TimedOut"},
            {"VM_OUTPUT": "no key here"},
            {"DUMP_SIZE": "-1"},
            {"DUMP_SIZE": "0"},
            {"PING": "ConnectionLost"},
            {"FAIL": "send-command"},
        ],
    )
    def test_nothing_is_destroyed_without_a_usable_dump(
        self, host: Path, broken: dict[str, str]
    ) -> None:
        result = collector(host, "down", **broken)

        assert result.returncode == 1
        assert "nothing was destroyed" in result.stderr
        assert (host / "vm").exists()
        assert not {"apply vm", "delete-parameters"} & set(changes(host))

    @pytest.mark.parametrize(
        "broken", [{"VM_OUTPUT": "no key here"}, {"DUMP_SIZE": "-1"}, {"DUMP_SIZE": "0"}]
    )
    def test_collecting_resumes_when_the_operators_check_of_the_dump_fails(
        self, host: Path, broken: dict[str, str]
    ) -> None:
        result = collector(host, "down", **broken)

        assert (host / "vm-script").read_text().rstrip().endswith("start.sh")
        assert "collecting again" in result.stderr

    def test_it_says_when_collecting_could_not_be_resumed(self, host: Path) -> None:
        result = collector(host, "down", PING="ConnectionLost")

        assert "COLLECTION MAY BE STOPPED" in result.stderr

    def test_a_failed_destroy_says_that_collecting_stopped_and_where_the_dump_is(
        self, host: Path
    ) -> None:
        result = collector(host, "down", FAIL="apply|")

        assert result.returncode == 1
        assert "Collection has stopped" in result.stderr
        assert DUMP_KEY in result.stdout

    def test_the_override_destroys_a_vm_that_cannot_be_dumped(self, host: Path) -> None:
        result = collector(host, "down", "--skip-final-dump", PING="ConnectionLost")

        assert result.returncode == 0, result.stderr
        assert changes(host) == ["apply vm", "delete-parameters"]

    def test_anything_but_yes_changes_nothing(self, host: Path) -> None:
        result = collector(host, "down", answer="no")

        assert result.returncode == 1
        assert changes(host) == []

    @pytest.mark.parametrize("arguments", [["down"], ["down", "--skip-final-dump"]])
    def test_it_never_runs_terraform_on_the_dump_bucket(
        self, host: Path, arguments: list[str]
    ) -> None:
        collector(host, *arguments)

        assert not [c for c in calls(host) if c[0] == "terraform" and "storage" in " ".join(c)]

    @pytest.mark.parametrize("failure", ["apply|", "delete-parameters"])
    def test_a_rerun_after_a_failure_finishes_the_job(self, host: Path, failure: str) -> None:
        assert collector(host, "down", FAIL=failure).returncode == 1

        result = collector(host, "down")

        assert result.returncode == 0, result.stderr
        assert not (host / "vm").exists()
        assert changes(host)[-1] == "delete-parameters"


class TestFinalDump:
    """The script `down` runs on the VM, against stand-ins for what it calls there."""

    def final_dump(self, vm: Path, **scripts: str) -> subprocess.CompletedProcess[str]:
        here = vm / "opt" / "odds" / "deployment" / "collector"
        here.mkdir(parents=True)
        (vm / "bin").mkdir()
        stand_ins = {here / f"{name}.sh": body for name, body in scripts.items()}
        for path, body in (stand_ins | {vm / "bin" / "systemctl": "exit 0"}).items():
            path.write_text(f"#!/bin/bash\n{body}\n")
            path.chmod(0o755)
        script = FINAL_DUMP_SCRIPT.replace("/opt/odds", str(vm / "opt" / "odds"))
        script = script.replace("/run/odds-collector.lock", str(vm / "lock"))
        return subprocess.run(
            ["bash", "-c", f"set -euo pipefail\n{script}"],
            env={"PATH": f"{vm / 'bin'}:/usr/bin:/bin"},
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_a_failed_usage_history_warns_with_its_reason_and_keeps_the_dump(
        self, tmp_path: Path
    ) -> None:
        result = self.final_dump(
            tmp_path, dump="echo DUMP_KEY=key", usage="echo AccessDenied >&2; exit 1"
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[0] == "DUMP_KEY=key"
        assert "AccessDenied" in result.stdout
        assert "WARNING" in result.stdout

    def test_a_commit_without_the_usage_script_keeps_the_dump(self, tmp_path: Path) -> None:
        result = self.final_dump(tmp_path, dump="echo DUMP_KEY=key")

        assert result.returncode == 0, result.stderr
        assert "DUMP_KEY=key" in result.stdout.splitlines()

    def test_a_failed_dump_resumes_collecting_and_fails(self, tmp_path: Path) -> None:
        result = self.final_dump(
            tmp_path, dump="exit 1", start="echo resumed", usage="echo saved usage"
        )

        assert result.returncode == 1
        assert result.stdout.splitlines() == ["resumed"]


class TestInterrupt:
    def test_ctrl_c_lets_terraform_finish_before_the_script_exits(self, host: Path) -> None:
        (host / "vm").touch()
        script = subprocess.Popen(
            [sys.executable, str(SCRIPT), "down", "--skip-final-dump"],
            env={
                "PATH": str(host / "bin"),
                "HOME": str(host),
                "STAND_IN_DIR": str(host),
                "SLOW_APPLY": "1",
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        assert script.stdin is not None
        script.stdin.write("yes\n")
        script.stdin.flush()
        deadline = time.monotonic() + 30
        while not (host / "applying").exists() and time.monotonic() < deadline:
            time.sleep(0.05)

        os.killpg(script.pid, signal.SIGINT)
        _, errors = script.communicate(timeout=30)

        assert script.returncode == 1
        assert (host / "state-saved").exists()
        assert "was interrupted" in errors
        assert "Collection has stopped" in errors


class TestVmSchedule:
    def test_the_cron_jobs_that_seed_an_empty_database(self) -> None:
        """Without them a new collector has no events and its collectors stay dormant."""
        settings = {
            "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
            "BETFAIR_USERNAME": "user",
            "BETFAIR_PASSWORD": "password",
            "BETFAIR_APP_KEY": "key",
            "UV_ENV_FILE": "schedules/production.env schedules/aws.env",
        }
        output = subprocess.run(
            ["uv", "run", "--no-sync", "python", "deployment/collector/cron_jobs.py"],
            cwd=REPO_ROOT,
            env={"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **settings},
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout

        assert output.split() == [
            "fetch-espn-games-bundesliga",
            "fetch-espn-games-championship",
            "fetch-espn-games-epl",
            "fetch-espn-games-laliga",
            "fetch-espn-games-ligue1",
            "fetch-espn-games-nba",
            "fetch-espn-games-seriea",
            "fetch-mlb-probables-mlb",
        ]
