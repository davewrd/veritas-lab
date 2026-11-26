import hashlib
import json
import os
import secrets
import subprocess
import time
import uuid
from pathlib import Path

CAPTURE_ID = "20261126T133902883311Z"

BACKUP_DIR = Path(".veritas-private") / CAPTURE_ID
COMPOSE_FILE = Path("lab/miniflux/experiments/compose.yaml")

RUN_ID = uuid.uuid4().hex[:12]
PROJECT = f"veritas-exp-{RUN_ID}"


def run_command(
    args: list[str],
    *,
    input_data: bytes | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    result = subprocess.run(
        args,
        input=input_data,
        capture_output=True,
        env=env,
        timeout=120,
        check=False,
    )

    if result.returncode != 0:
        # Do not print command stderr: it may contain SQL or seccrets
        raise RuntimeError(
            f"Experiment operation failed with exit code {result.returncode}"
        )

    return result.stdout


def verify_backup() -> None:
    manifest = json.loads((BACKUP_DIR / "manifest.json").read_text())

    for filename, key in (
        ("database.dump", "database_sha256"),
        ("roles.sql", "roles_sha256"),
    ):
        contents = (BACKUP_DIR / filename).read_bytes()
        actual = hashlib.sha256(contents).hexdigest()

        if not contents or actual != manifest[key]:
            raise RuntimeError(f"Invalid backup: {filename}")


def compose(*args: str, env: dict[str, str]) -> bytes:
    return run_command(
        [
            "docker",
            "compose",
            "-f",
            str(COMPOSE_FILE),
            "-p",
            PROJECT,
            *args,
        ],
        env=env,
    )


def restore() -> None:
    verify_backup()

    manifest = json.loads(
        (BACKUP_DIR / "manifest.json").read_text()
    )

    if manifest.get("source_project") != "veritas-failing":
        raise RuntimeError("Unexpected capture source")

    if manifest.get("source_container") != "veritas-failing-db-1":
        raise RuntimeError("Unexpected source container")

    # Refuses to reuse resources from a previous attempt
    existing = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"label=com.docker.compose.project={PROJECT}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    if existing.stdout.strip():
        raise RuntimeError("Experiment project already has containers; refusing reuse")

    bootstrap_password = secrets.token_urlsafe(32)

    env = os.environ.copy()
    env["VERITAS_BOOTSTRAP_PASSWORD"] = bootstrap_password

    # Each experiment has independent state and Docker resources.


    run_directory = Path(".veritas-private") / "runs" / RUN_ID
    run_directory.mkdir(parents=True, mode=0o700)

    state_file = run_directory / "restore-state.json"

    with state_file.open("x") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(
            {
                "run_id": RUN_ID,
                "capture_id": CAPTURE_ID,
                "project": PROJECT,
                "status": "provisioning",
            },
            output,
            indent=2,
        )

    print("Creating isolated PostgreSQL experiment...")

    compose("up", "-d", "db", env=env)

    container_id = compose("ps", "-q", "db", env=env).decode().strip()

    if not container_id:
        raise RuntimeError("Experiment database container not found")

    print("Waiting for PostgreSQL...")

    for _ in range(30):
        status = (
            run_command(
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{.State.Health.Status}}",
                    container_id,
                ]
            )
            .decode()
            .strip()
        )

        if status == "healthy":
            break

        time.sleep(2)
    else:
        raise RuntimeError("Experiment database did not become healthy")

    print("Restoring captured PostgreSQL roles...")

    run_command(
        [
            "docker",
            "exec",
            "-i",
            container_id,
            "psql",
            "-X",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "postgres",
            "-d",
            "postgres",
        ],
        input_data=(BACKUP_DIR / "roles.sql").read_bytes(),
    )

    print("Restoring captured application database...")

    run_command(
        [
            "docker",
            "exec",
            "-i",
            container_id,
            "pg_restore",
            "-U",
            "postgres",
            "-d",
            "postgres",
            "--create",
            "--exit-on-error",
        ],
        input_data=(BACKUP_DIR / "database.dump").read_bytes(),
    )

    state_file.write_text(
        json.dumps(
            {
                "project": PROJECT,
                "container_id": container_id,
                "status": "restored_unverified",
            },
            indent=2,
        )
    )
    state_file.chmod(0o600)

    print()
    print("Database and role restore complete")
    print("Project:", PROJECT)
    print("Container:", container_id[:12])
    print("Status: restored_unverified")
    print("No experiment has been executed.")


if __name__ == "__main__":
    restore()
