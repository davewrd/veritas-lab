import argparse
import getpass
import hashlib
import json
import logging
import os
import secrets
import subprocess
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from veritas.execution.progress import (
    ExperimentEvent,
    ProgressCallback,
)
from veritas.experiments import ExperimentProposal

logger = logging.getLogger(__name__)

COMPOSE_FILE = Path("lab/miniflux/experiments/compose.yaml")
PRIVATE_ROOT = Path(".veritas-private")
EXPECTED_SOURCE = "veritas-failing"


def command(
    args: list[str],
    *,
    data: bytes | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        input=data,
        capture_output=True,
        env=env,
        timeout=timeout,
        check=False,
    )


def checked(
    args: list[str],
    *,
    data: bytes | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    result = command(args, data=data, env=env)
    if result.returncode:
        # SQL and credentials may appear in diagnostic output.
        raise RuntimeError(f"Operation failed (exit {result.returncode})")
    return result.stdout


def load_capture(capture_id: str) -> Path:
    if not capture_id.isascii() or not capture_id.isalnum():
        raise ValueError("Invalid capture ID")

    directory = PRIVATE_ROOT / capture_id

    if directory.is_symlink():
        raise RuntimeError("Capture directory cannot be a symlink")

    manifest = json.loads((directory / "manifest.json").read_text())

    if manifest.get("run_id") != capture_id:
        raise RuntimeError("Capture identity mismatch")

    if manifest.get("source_project") != EXPECTED_SOURCE:
        raise RuntimeError("Unexpected source project")

    if manifest.get("source_container") != "veritas-failing-db-1":
        raise RuntimeError("Unexpected source container")

    for name, field in (
        ("database.dump", "database_sha256"),
        ("roles.sql", "roles_sha256"),
    ):
        path = directory / name

        if path.is_symlink():
            raise RuntimeError("Capture file cannot be a symlink")

        content = path.read_bytes()

        if not content or hashlib.sha256(content).hexdigest() != manifest[field]:
            raise RuntimeError(f"Capture verification failed: {name}")

    return directory


def compose(
    project: str,
    env: dict[str, str],
    *arguments: str,
) -> bytes:
    return checked(
        [
            "docker",
            "compose",
            "-f",
            str(COMPOSE_FILE),
            "-p",
            project,
            *arguments,
        ],
        env=env,
    )


def ensure_unused(project: str) -> None:
    checks = (
        ("ps", "-aq"),
        ("volume", "ls", "-q"),
        ("network", "ls", "-q"),
    )

    for subcommand in checks:
        result = checked(
            [
                "docker",
                *subcommand,
                "--filter",
                f"label=com.docker.compose.project={project}",
            ]
        )

        if result.strip():
            raise RuntimeError("Experiment resources already exist")


def start_database(
    project: str,
    env: dict[str, str],
    capture: Path,
) -> str:
    compose(project, env, "up", "-d", "db")

    container = compose(project, env, "ps", "-q", "db").decode().strip()

    if not container:
        raise RuntimeError("Database container not found")

    owner = (
        checked(
            [
                "docker",
                "inspect",
                "--format",
                '{{index .Config.Labels "com.docker.compose.project"}}',
                container,
            ]
        )
        .decode()
        .strip()
    )

    if owner != project:
        raise RuntimeError("Unexpected container ownership")

    for _ in range(30):
        status = (
            checked(
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{.State.Health.Status}}",
                    container,
                ]
            )
            .decode()
            .strip()
        )

        if status == "healthy":
            break

        if status == "unhealthy":
            raise RuntimeError("Database became unhealthy")

        time.sleep(2)
    else:
        raise RuntimeError("Database readiness timed out")

    checked(
        [
            "docker",
            "exec",
            "-i",
            container,
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "postgres",
            "-d",
            "postgres",
        ],
        data=(capture / "roles.sql").read_bytes(),
    )

    checked(
        [
            "docker",
            "exec",
            "-i",
            container,
            "pg_restore",
            "-U",
            "postgres",
            "-d",
            "postgres",
            "--create",
            "--exit-on-error",
        ],
        data=(capture / "database.dump").read_bytes(),
    )

    return container


def authenticate(project: str, password: str) -> str:
    network = f"{project}_experiment"

    # Test across the Docker network, not localhost inside PostgreSQL.
    result = command(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            network,
            "postgres:17",
            "sh",
            "-c",
            (
                "IFS= read -r PGPASSWORD; export PGPASSWORD; "
                "exec psql -h db -U miniflux "
                "-d miniflux -w -Atc 'SELECT 1'"
            ),
        ],
        data=(password + "\n").encode(),
        timeout=45,
    )

    if result.returncode == 0 and result.stdout.strip() == b"1":
        return "authenticated"

    if b"password authentication failed" in result.stderr.lower():
        return "authentication_rejected"

    return "indeterminate"


def user_count(container: str) -> int:
    result = checked(
        [
            "docker",
            "exec",
            container,
            "psql",
            "-U",
            "postgres",
            "-d",
            "miniflux",
            "-Atc",
            "SELECT COUNT(*) FROM users;",
        ]
    )

    return int(result.decode().strip())


def reconcile(container: str, password: str) -> None:
    # Fixed role, fixed operation, SQL sent over stdin.
    # This is restricted to the trusted disposable lab fixture.
    escaped = password.replace("'", "''")

    sql = f"ALTER ROLE miniflux PASSWORD '{escaped}';\n"

    checked(
        [
            "docker",
            "exec",
            "-i",
            container,
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "postgres",
            "-d",
            "postgres",
        ],
        data=sql.encode(),
    )


def run_arm(
    capture: Path,
    password: str,
    *,
    treatment: bool,
    progress: ProgressCallback | None = None,
) -> dict:
    arm = "treatment" if treatment else "control"

    def emit(
        status: Literal["started", "completed", "failed"],
        message: str,
    ) -> None:
        if progress is None:
            return

        try:
            progress(
                ExperimentEvent(
                    arm=arm,
                    status=status,
                    message=message,
                )
            )
        except Exception:  # noqa: BLE001
            logger.warning("Experiment progress callback failed")

    project = f"veritas-exp-{uuid.uuid4().hex[:12]}"
    bootstrap = secrets.token_urlsafe(32)

    env = os.environ.copy()
    env["VERITAS_BOOTSTRAP_PASSWORD"] = bootstrap
    env["VERITAS_DATABASE_URL"] = "unused-for-database-only-stage"
    env["VERITAS_ADMIN_PASSWORD"] = "unused-for-database-only-stage"

    ensure_unused(project)

    result = {
        "arm": arm,
        "project": project,
        "status": "incomplete",
        "cleanup": "not_attempted",
    }

    try:
        emit("started", "Restoring fresh database")

        container = start_database(project, env, capture)

        emit("Completed", "Fresh database restored")

        baseline = authenticate(project, password)
        initial_users = user_count(container)

        result["baseline_auth"] = baseline
        result["initial_users"] = initial_users

        if baseline != "authentication_rejected":
            raise RuntimeError("Baseline did not reproduce credential rejection")

        emit("completed", "Baseline authentication rejection reproduced")

        if treatment:
            require_experiment_owner(container, project)

            emit("started", "Reconciling credential")

            reconcile(container, password)

            emit("completed", "Credential reconciled")
        else:
            emit("completed", "Original credential preserved")

        result["final_auth"] = authenticate(project, password)
        result["final_users"] = user_count(container)

        if result["final_auth"] == "indeterminate":
            raise RuntimeError("Authentication verification indeterminate")

        if result["final_users"] != initial_users:
            raise RuntimeError("User count changed during experiment")

        emit(
            "completed",
            f"Final authentication: {result['final_auth']}",
        )

        emit("started", "Verifying application readiness")

        from veritas.execution.miniflux_recovery import (
            verify_miniflux_readiness,
        )

        observation = verify_miniflux_readiness(
            project,
            env,
            password,
        )

        result["application_readiness"] = observation.status
        result["application_diagnostics"] = asdict(observation)

        emit(
            "completed",
            f"Application readiness: {observation.status}",
        )

        result["status"] = "completed"

    except (
        RuntimeError,
        ValueError,
        subprocess.TimeoutExpired,
        subprocess.SubprocessError,
        OSError,
        KeyError,
    ) as exc:
        result["status"] = "failed"
        result["error"] = type(exc).__name__
        emit("failed", "Experiment arm failed")

    finally:
        # Only this randomly generated project's Compose resources.
        try:
            compose(project, env, "down", "-v", "--remove-orphans")
            result["cleanup"] = "completed"
            emit("completed", "Disposable resources removed")
        except (
            RuntimeError,
            subprocess.TimeoutExpired,
            subprocess.SubprocessError,
            OSError,
        ) as exc:
            result["cleanup"] = "failed"
            result["cleanup_error"] = type(exc).__name__
            emit("failed", "Disposable resource cleanup failed")

    return result


def execute_experiment(
    proposal: ExperimentProposal,
    *,
    capture_id: str,
    password: str,
    source_app_container_id: str,
    progress: ProgressCallback | None = None,
) -> dict:
    """Execute an admitted lab experiment using trusted operations."""

    if proposal.kind != "reconcile_database_credential":
        raise ValueError(f"Experiment kind not yet executable: {proposal.kind}")

    capture = load_capture(capture_id)

    manifest = json.loads((capture / "manifest.json").read_text())

    if manifest.get("source_app_container_id") != source_app_container_id:
        raise RuntimeError(
            "Experiment capture does not match the configured application"
        )

    run_id = uuid.uuid4().hex
    run_dir = PRIVATE_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, mode=0o700)

    # Freeze the propsal and prediction before any intervention
    admitted_file = run_dir / "admitted-proposal.json"
    with admitted_file.open("x") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(
            {
                "run_id": run_id,
                "capture_id": capture_id,
                "proposal": proposal.model_dump(),
                "status": "admitted",
            },
            output,
            indent=2,
        )

    control = run_arm(
        capture,
        password,
        treatment=False,
        progress=progress,
    )

    treatment = run_arm(
        capture,
        password,
        treatment=True,
        progress=progress,
    )

    passed = (
        control.get("status") == "completed"
        and treatment.get("status") == "completed"
        and control.get("baseline_auth") == "authentication_rejected"
        and treatment.get("baseline_auth") == "authentication_rejected"
        and control.get("final_auth") == "authentication_rejected"
        and treatment.get("final_auth") == "authenticated"
        and control.get("cleanup") == "completed"
        and treatment.get("cleanup") == "completed"
    )

    application_recovery_passed = (
        passed
        and control.get("application_readiness") == "failed"
        and treatment.get("application_readiness") == "ready"
    )

    outcome = {
        "run_id": run_id,
        "capture_id": capture_id,
        "experiment_kind": proposal.kind,
        "scope": "miniflux_application_recovery",
        "control": control,
        "treatment": treatment,
        "contrast_passed": passed,
        "application_recovery_passed": application_recovery_passed,
    }

    destination = run_dir / "result.json"
    with destination.open("x") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(outcome, output, indent=2)

    return outcome


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-id", required=True)
    args = parser.parse_args()

    capture = load_capture(args.capture_id)
    password = getpass.getpass("Declared database password B: ")

    run_id = uuid.uuid4().hex
    run_dir = PRIVATE_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, mode=0o700)

    print("\nVERITAS — Controlled Credential Experiment", flush=True)
    print("Original environments will not be modified.", flush=True)

    def report_progress(event: ExperimentEvent) -> None:
        print(
            f"[{event.arm}] {event.message}",
            flush=True,
        )

    control = run_arm(
        capture,
        password,
        treatment=False,
        progress=report_progress,
    )

    treatment = run_arm(
        capture,
        password,
        treatment=True,
        progress=report_progress,
    )

    passed = (
        control.get("status") == "completed"
        and treatment.get("status") == "completed"
        and control.get("baseline_auth") == "authentication_rejected"
        and treatment.get("baseline_auth") == "authentication_rejected"
        and control.get("final_auth") == "authentication_rejected"
        and treatment.get("final_auth") == "authenticated"
        and control.get("cleanup") == "completed"
        and treatment.get("cleanup") == "completed"
    )

    outcome = {
        "run_id": run_id,
        "capture_id": args.capture_id,
        "scope": "database_authentication_contrast_only",
        "control": control,
        "treatment": treatment,
        "contrast_passed": passed,
    }

    destination = run_dir / "result.json"
    with destination.open("x") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(outcome, output, indent=2)

    print("\nExperiment result:")
    print(json.dumps(outcome, indent=2))

    if not passed:
        raise SystemExit(1)


def require_experiment_owner(container: str, project: str) -> None:
    owner = (
        checked(
            [
                "docker",
                "inspect",
                "--format",
                '{{index .Config.Labels "com.docker.compose.project"}}',
                container,
            ]
        )
        .decode()
        .strip()
    )

    if owner != project or not project.startswith("veritas-exp-"):
        raise RuntimeError(
            "Credential intervention rejected: invalid experiment ownership"
        )


if __name__ == "__main__":
    main()
