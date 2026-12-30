"""Run a temporary collector on AWS while the production host is unreachable.

    uv run python scripts/collector.py plan      # show what `up` would create, change nothing
    uv run python scripts/collector.py up        # create the VM, or move it to another commit
    uv run python scripts/collector.py status
    uv run python scripts/collector.py down      # save the data to S3, then destroy the VM

Needs `terraform`, `aws` and `git` on PATH, AWS credentials, and the collector's secrets in the
.env file. The runbook is wiki/operations/howto-collect-on-aws.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[1]
TERRAFORM = REPO_ROOT / "deployment" / "collector"
STORAGE = TERRAFORM / "storage"
VM = TERRAFORM / "vm"

REGION = "eu-west-2"
REPO_URL = "https://github.com/Acusick1/odds.git"
VM_REPO = "/opt/odds"
VM_SCRIPTS = "deployment/collector"

ENV_PARAMETER = "/odds-collector/env"
CERT_PARAMETER = "/odds-collector/betfair-cert"
KEY_PARAMETER = "/odds-collector/betfair-key"
PARAMETERS = (ENV_PARAMETER, CERT_PARAMETER, KEY_PARAMETER)

BETFAIR_SETTINGS = ("BETFAIR_USERNAME", "BETFAIR_PASSWORD", "BETFAIR_APP_KEY")
# The collector's own webhook and ping URL, so its alerts are never taken for production's.
ALERT_SETTINGS = {
    "COLLECTOR_DISCORD_WEBHOOK_URL": "DISCORD_WEBHOOK_URL",
    "COLLECTOR_DEAD_MANS_SWITCH_URL": "DEAD_MANS_SWITCH_URL",
}
CERT_SETTINGS = ("BETFAIR_CERT_FILE", "BETFAIR_CERT_KEY")
VM_SETTINGS = {
    "DATABASE_URL": "postgresql+asyncpg://postgres:postgres@localhost:5433/odds",
    "BETFAIR_CERT_FILE": ".betfair/client.crt",
    "BETFAIR_CERT_KEY": ".betfair/client.key",
    "ALERT_ENABLED": "true",
}

POLL_SECONDS = 5
ONLINE_TIMEOUT_SECONDS = 600
COMMAND_TIMEOUT_SECONDS = 3600


class CollectorError(Exception):
    """A failure the operator has to act on; its message is all they need."""


@dataclass(frozen=True)
class Secrets:
    env_file: str
    cert: str
    key: str
    has_nba_key: bool


def step(message: str) -> None:
    print(f"==> {message}", flush=True)


def run(command: list[str], *, name: str | None = None) -> str:
    """Run a command and return its output; its own error text is the failure message."""
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise CollectorError(f"{name or command[0]} failed: {result.stderr.strip()}")
    return result.stdout


def aws(*arguments: str) -> Any:
    output = run(
        ["aws", "--region", REGION, "--output", "json", *arguments],
        name=f"aws {' '.join(arguments[:2])}",
    )
    return json.loads(output) if output.strip() else None


def terraform(directory: Path, *arguments: str) -> None:
    """Run Terraform with its output on the operator's terminal."""
    process = subprocess.Popen(["terraform", f"-chdir={directory}", *arguments])
    interrupted = False
    while True:
        try:
            failed = process.wait() != 0
            break
        except KeyboardInterrupt:
            # Ctrl-C reaches Terraform too. Killing it would lose its state and leave the lock.
            interrupted = True
    if failed or interrupted:
        outcome = "was interrupted" if interrupted else "failed"
        raise CollectorError(f"terraform {arguments[0]} {outcome} in {directory.name}")


def dump_bucket(account: str) -> str:
    return f"odds-collector-dumps-{account}"


def confirm(question: str) -> None:
    print(f"\n{question} Type 'yes' to continue: ", end="", flush=True)
    if sys.stdin.readline().strip() != "yes":
        raise CollectorError("not confirmed; nothing was changed")


def require_tools() -> None:
    missing = [tool for tool in ("terraform", "aws", "git") if shutil.which(tool) is None]
    if missing:
        raise CollectorError(f"not on PATH: {', '.join(missing)}")


def account_id() -> str:
    return str(aws("sts", "get-caller-identity")["Account"])


def dotenv_line(name: str, value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"{name}='{escaped}'"


def load_secrets(env_path: Path) -> Secrets:
    """The secrets `up` copies to AWS, or an error naming every setting that is missing."""
    if not env_path.is_file():
        raise CollectorError(f"{env_path} not found; name the file with --env-file")
    settings = {name: value for name, value in dotenv_values(env_path).items() if value}
    problems = [
        f"{name} is not set"
        for name in (*BETFAIR_SETTINGS, *CERT_SETTINGS, *ALERT_SETTINGS)
        if name not in settings
    ]
    keys_setting = settings.get("ODDS_API_KEYS") or settings.get("ODDS_API_KEY") or ""
    odds_api_keys = [key.strip() for key in keys_setting.split(",") if key.strip()]
    if not odds_api_keys:
        problems.append("neither ODDS_API_KEYS nor ODDS_API_KEY is set")
    files = {
        name: env_path.resolve().parent / settings[name]
        for name in CERT_SETTINGS
        if name in settings
    }
    problems += [f"{name}: {path} not found" for name, path in files.items() if not path.is_file()]
    if problems:
        raise CollectorError(f"{env_path}: " + "; ".join(problems))

    vm_settings = (
        {"ODDS_API_KEYS": ",".join(odds_api_keys)}
        | {name: settings[name] for name in BETFAIR_SETTINGS}
        | {vm_name: settings[name] for name, vm_name in ALERT_SETTINGS.items()}
        | VM_SETTINGS
    )
    return Secrets(
        env_file="\n".join(dotenv_line(name, value) for name, value in vm_settings.items()),
        cert=files["BETFAIR_CERT_FILE"].read_text(),
        key=files["BETFAIR_CERT_KEY"].read_text(),
        has_nba_key=len(odds_api_keys) > 1,
    )


def resolve_commit(revision: str) -> str:
    """The full hash of a pushed commit that holds the collector's scripts."""
    git = ["git", "-C", str(REPO_ROOT)]
    run([*git, "fetch", "--quiet", "--prune", "origin"])
    commit = run([*git, "rev-parse", "--verify", f"{revision}^{{commit}}"]).strip()
    if not run([*git, "branch", "--remotes", "--contains", commit]).strip():
        raise CollectorError(f"{commit[:12]} is not on GitHub; push it first")
    try:
        run([*git, "cat-file", "-e", f"{commit}:{VM_SCRIPTS}/setup.sh"])
    except CollectorError as error:
        raise CollectorError(f"{commit[:12]} predates the collector's setup script") from error
    return commit


def find_instance() -> str | None:
    """The collector VM, whatever its state, unless it is terminated or going."""
    reservations = aws(
        "ec2",
        "describe-instances",
        "--filters",
        "Name=tag:Project,Values=odds-collector",
        "Name=instance-state-name,Values=pending,running,stopping,stopped",
    )["Reservations"]
    instances = [
        str(instance["InstanceId"])
        for reservation in reservations
        for instance in reservation["Instances"]
    ]
    if len(instances) > 1:
        raise CollectorError(f"several collector VMs exist: {', '.join(instances)}")
    return instances[0] if instances else None


def is_online(instance: str) -> bool:
    agents = aws(
        "ssm",
        "describe-instance-information",
        "--filters",
        f"Key=InstanceIds,Values={instance}",
    )["InstanceInformationList"]
    return any(agent["PingStatus"] == "Online" for agent in agents)


def wait_until_online(instance: str) -> None:
    deadline = time.monotonic() + ONLINE_TIMEOUT_SECONDS
    while not is_online(instance):
        if time.monotonic() > deadline:
            raise CollectorError(f"{instance} did not register with Session Manager")
        time.sleep(POLL_SECONDS)


def run_on_vm(instance: str, script: str) -> str:
    """Run a bash script on the VM as root through SSM; print and return its output."""
    if not is_online(instance):
        raise CollectorError(f"{instance} is not reachable through Session Manager")
    request = {
        "InstanceIds": [instance],
        "DocumentName": "AWS-RunShellScript",
        "Parameters": {
            "commands": ["#!/bin/bash", "set -euo pipefail", *script.strip().splitlines()],
            "executionTimeout": [str(COMMAND_TIMEOUT_SECONDS)],
        },
    }
    sent = aws("ssm", "send-command", "--cli-input-json", json.dumps(request))
    command_id = str(sent["Command"]["CommandId"])
    deadline = time.monotonic() + COMMAND_TIMEOUT_SECONDS + ONLINE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        # Listing is empty, not an error, until the command reaches the VM's queue.
        listed = aws(
            "ssm",
            "list-command-invocations",
            "--command-id",
            command_id,
        )["CommandInvocations"]
        if listed and listed[0]["Status"] not in ("Pending", "InProgress", "Delayed", "Cancelling"):
            break
        time.sleep(POLL_SECONDS)
    else:
        raise CollectorError(f"no result from {instance} for command {command_id}")

    result = aws(
        "ssm",
        "get-command-invocation",
        "--command-id",
        command_id,
        "--instance-id",
        instance,
    )
    output = str(result["StandardOutputContent"])
    print(output.rstrip(), flush=True)
    if result["Status"] != "Success":
        raise CollectorError(
            f"the command on the VM ended {result['Status']}:\n"
            f"{str(result['StandardErrorContent']).strip()}"
        )
    return output


def put_parameter(name: str, value: str) -> None:
    request = {"Name": name, "Value": value, "Type": "SecureString", "Overwrite": True}
    # An argument would show the secret in the process list, and the CLI cannot read the request
    # from a pipe, so it goes through a file only this user can read.
    with tempfile.NamedTemporaryFile("w", suffix=".json") as file:
        json.dump(request, file)
        file.flush()
        aws("ssm", "put-parameter", "--cli-input-json", f"file://{file.name}")


def plan_directory(directory: Path, plan_file: Path, *options: str) -> None:
    step(f"terraform plan: {directory.name}")
    terraform(directory, "init", "-input=false", "-no-color")
    terraform(directory, "plan", *options, "-input=false", "-no-color", f"-out={plan_file}")


def refuse_vm_replacement(plan_file: Path) -> None:
    """Stop when applying the plan would delete the VM, and its uncollected data with it."""
    planned = json.loads(run(["terraform", f"-chdir={VM}", "show", "-json", str(plan_file)]))
    for change in planned.get("resource_changes", []):
        if change["type"] == "aws_instance" and "delete" in change["change"]["actions"]:
            raise CollectorError(
                "this plan would replace the VM and lose its database; run `down` first"
            )


@dataclass(frozen=True)
class CreationPlans:
    storage: Path
    vm: Path


def plan_creation(directory: Path) -> CreationPlans:
    """Plan both Terraform directories, printing the plans and saving them in ``directory``."""
    plans = CreationPlans(storage=directory / "storage", vm=directory / "vm")
    plan_directory(STORAGE, plans.storage)
    plan_directory(VM, plans.vm)
    refuse_vm_replacement(plans.vm)
    return plans


def plan(revision: str) -> None:
    require_tools()
    commit = resolve_commit(revision)
    print(f"AWS account {account_id()}, commit {commit[:12]}")
    with tempfile.TemporaryDirectory() as directory:
        plan_creation(Path(directory))
    step("plan only: nothing was changed")


def up(revision: str, env_path: Path) -> None:
    step("checking")
    require_tools()
    secrets = load_secrets(env_path)
    commit = resolve_commit(revision)
    print(f"AWS account {account_id()}, commit {commit[:12]}")
    if not secrets.has_nba_key:
        print(
            "WARNING: one Odds API key: fetch-odds-nba will fail until ODDS_API_KEYS holds "
            "<EPL key>,<NBA key> and `up` is run again"
        )

    with tempfile.TemporaryDirectory() as directory:
        plans = plan_creation(Path(directory))
        confirm(f"Apply both plans and run {commit[:12]} on the VM?")
        step("creating the dump bucket")
        terraform(STORAGE, "apply", "-input=false", "-no-color", str(plans.storage))
        step("storing the secrets")
        put_parameter(ENV_PARAMETER, secrets.env_file)
        put_parameter(CERT_PARAMETER, secrets.cert)
        put_parameter(KEY_PARAMETER, secrets.key)
        step("creating the VM")
        terraform(VM, "apply", "-input=false", "-no-color", str(plans.vm))

    instance = find_instance()
    if instance is None:
        raise CollectorError("terraform applied, but no collector VM exists")
    step(f"waiting for {instance}")
    wait_until_online(instance)
    step("setting up the VM")
    run_on_vm(instance, setup_script(commit))
    step("set up; check it with `status`")


def setup_script(commit: str) -> str:
    """Fetch the commit beside the running collector, then hand over to its setup script."""
    quoted = shlex.quote(commit)
    return f"""
command -v git >/dev/null || dnf install -y -q git >/dev/null
id odds >/dev/null 2>&1 || useradd --create-home odds
install -d -o odds -g odds {VM_REPO}
[ -d {VM_REPO}/.git ] || runuser -u odds -- git clone --quiet {REPO_URL} {VM_REPO}
runuser -u odds -- git -C {VM_REPO} fetch --quiet origin
runuser -u odds -- git -C {VM_REPO} show {quoted}:{VM_SCRIPTS}/setup.sh >/root/collector-setup.sh
bash /root/collector-setup.sh {quoted}
"""


FINAL_DUMP_SCRIPT = f"""
exec 9>/run/odds-collector.lock
flock -w 600 9 || {{ echo "another setup or dump is still running on the VM; try again when it ends" >&2; exit 1; }}
export COLLECTOR_LOCKED=1
systemctl stop odds-collector 2>/dev/null || true
if ! {VM_REPO}/{VM_SCRIPTS}/dump.sh final; then
    {VM_REPO}/{VM_SCRIPTS}/start.sh
    exit 1
fi
timeout 300 {VM_REPO}/{VM_SCRIPTS}/usage.sh 2>&1 || echo "WARNING: the CPU and memory history was not saved"
"""


def stored_dumps(account: str) -> list[dict[str, Any]]:
    """The dumps in the bucket, oldest first; their keys start with the time."""
    listed = aws(
        "s3api",
        "list-objects-v2",
        "--bucket",
        dump_bucket(account),
        "--prefix",
        "dumps/",
    )
    return sorted((listed or {}).get("Contents", []), key=lambda dump: str(dump["Key"]))


def status() -> None:
    require_tools()
    account = account_id()
    instance = find_instance()
    vm_error: CollectorError | None = None
    if instance is None:
        print("VM         none")
    elif not is_online(instance):
        print(f"VM         {instance}, NOT REACHABLE")
    else:
        print(f"VM         {instance}, online")
        try:
            run_on_vm(instance, f"{VM_REPO}/{VM_SCRIPTS}/status.sh")
        except CollectorError as error:
            vm_error = error
    try:
        dumps = stored_dumps(account)
    except CollectorError as error:
        if "NoSuchBucket" not in str(error):
            raise
        dumps = []
    if dumps:
        latest = dumps[-1]
        print(f"Latest dump {latest['Key']}, {latest['Size']} bytes, {latest['LastModified']}")
    else:
        print("Latest dump none")
    if vm_error is not None:
        raise vm_error


def save_final_dump(instance: str, account: str) -> str:
    """Stop the scheduler and dump its database; the key of the dump, seen in the bucket."""
    output = run_on_vm(instance, FINAL_DUMP_SCRIPT)
    keys = [
        line.removeprefix("DUMP_KEY=")
        for line in output.splitlines()
        if line.startswith("DUMP_KEY=")
    ]
    if len(keys) != 1:
        raise CollectorError("the VM did not report a stored dump")
    sizes = {str(dump["Key"]): int(dump["Size"]) for dump in stored_dumps(account)}
    if not sizes.get(keys[0]):
        raise CollectorError(f"{keys[0]} is not in the bucket")
    return keys[0]


def resume_collecting(instance: str) -> str:
    """Start the scheduler again after a teardown that stopped short; say how that went."""
    try:
        run_on_vm(instance, f"{VM_REPO}/{VM_SCRIPTS}/start.sh")
    except (CollectorError, KeyboardInterrupt):
        return "COLLECTION MAY BE STOPPED; check it with `status`"
    return "the collector is collecting again"


def save_final_dump_or_resume(instance: str, account: str) -> str:
    try:
        return save_final_dump(instance, account)
    except (CollectorError, KeyboardInterrupt) as error:
        reason = str(error) or "interrupted"
        raise CollectorError(
            f"no usable final dump, so nothing was destroyed: {reason}\n{resume_collecting(instance)}"
        ) from error


def down(*, skip_final_dump: bool) -> None:
    require_tools()
    account = account_id()
    instance = find_instance()
    dump_key: str | None = None

    with tempfile.TemporaryDirectory() as directory:
        plan_file = Path(directory) / "destroy"
        plan_directory(VM, plan_file, "-destroy")
        if instance is None:
            confirm("No VM exists. Remove what is left of the collector?")
        elif skip_final_dump:
            confirm(f"Destroy {instance} WITHOUT a final dump, losing data not yet in S3?")
        else:
            confirm(f"Stop collecting, dump the database to S3 and destroy {instance}?")
            step("saving the final dump")
            dump_key = save_final_dump_or_resume(instance, account)
            print(f"Final dump: s3://{dump_bucket(account)}/{dump_key}")
        step("destroying the VM")
        try:
            terraform(VM, "apply", "-input=false", "-no-color", str(plan_file))
        except CollectorError as error:
            raise CollectorError(
                f"{error}. Collection has stopped; run `down` again to finish"
            ) from error
    step("deleting the secrets")
    aws("ssm", "delete-parameters", "--names", *PARAMETERS)
    step("the collector is gone; its dumps are kept")


def parse_arguments(arguments: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="collector.py", description="Run a temporary collector on AWS."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    plan_command = commands.add_parser(
        "plan", help="show what `up` would create, without changing anything"
    )
    up_command = commands.add_parser(
        "up", help="create the collector, or move it to another commit"
    )
    for command in (plan_command, up_command):
        command.add_argument(
            "--commit", default="origin/main", help="pushed commit to run (default: origin/main)"
        )
    up_command.add_argument(
        "--env-file", type=Path, default=REPO_ROOT / ".env", help="file holding the secrets"
    )
    commands.add_parser("status", help="show whether the collector is working")
    down_command = commands.add_parser("down", help="save the data and destroy the collector")
    down_command.add_argument(
        "--skip-final-dump",
        action="store_true",
        help="destroy a VM that can no longer be dumped, losing data not yet in S3",
    )
    return parser.parse_args(arguments)


def fail(message: str) -> NoReturn:
    print(f"collector.py: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> None:
    options = parse_arguments(sys.argv[1:])
    os.environ["AWS_PAGER"] = ""
    try:
        if options.command == "plan":
            plan(options.commit)
        elif options.command == "up":
            up(options.commit, options.env_file)
        elif options.command == "status":
            status()
        else:
            down(skip_final_dump=options.skip_final_dump)
    except CollectorError as error:
        fail(str(error))
    except KeyboardInterrupt:
        fail("interrupted; check the collector with `status`")


if __name__ == "__main__":
    main()
