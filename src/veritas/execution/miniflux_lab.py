import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from veritas.execution.miniflux_identity import (
    ConfiguredDatabaseIdentity,
    resolve_miniflux_identity,
)

SOURCE_PROJECT = "veritas-failing"
SOURCE_CONTAINER = "veritas-failing-db-1"
DATABASE = "miniflux"
DATABASE_USER = "miniflux"

PRIVATE_ROOT = Path(".veritas-private")


def _capture_command(arguments: list[str], destination: Path) -> str:
    """Capture command output without printing protected contents."""

    result = subprocess.run(
        arguments,
        capture_output=True,
        timeout=60,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Database capture failed with exit code {result.returncode}"
        )

    # Exclusive creation prevents overwriting an existing artifact.
    with destination.open("xb") as output:
        os.fchmod(output.fileno(), 0o600)
        output.write(result.stdout)

    return hashlib.sha256(result.stdout).hexdigest()


def _source_database_container_id() -> str:
    result = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{.Id}}",
            SOURCE_CONTAINER,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    container_id = result.stdout.strip()
    if not container_id:
        raise RuntimeError("Source database container identity missing")

    return container_id


def capture_failing_state(
    expected_identity: ConfiguredDatabaseIdentity,
) -> dict:
    """Capture a known local fixture without modifying its containers."""

    if resolve_miniflux_identity() != expected_identity:
        raise RuntimeError("Application configuration changed before state capture")

    PRIVATE_ROOT.mkdir(mode=0o700, exist_ok=True)

    if PRIVATE_ROOT.is_symlink():
        raise RuntimeError("Private artifact root must not be a symlink")

    PRIVATE_ROOT.chmod(0o700)

    # Verify that the target is the expected Compose-owned container.
    inspect = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            '{{index .Config.Labels "com.docker.compose.project"}}',
            SOURCE_CONTAINER,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    if inspect.stdout.strip() != SOURCE_PROJECT:
        raise RuntimeError("Unexpected source container ownership")

    source_database_id = _source_database_container_id()

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    directory = PRIVATE_ROOT / run_id
    directory.mkdir(mode=0o700)

    database_file = directory / "database.dump"
    roles_file = directory / "roles.sql"

    database_sha = _capture_command(
        [
            "docker",
            "exec",
            SOURCE_CONTAINER,
            "pg_dump",
            "--username",
            DATABASE_USER,
            "--format",
            "custom",
            "--dbname",
            DATABASE,
        ],
        database_file,
    )

    roles_sha = _capture_command(
        [
            "docker",
            "exec",
            SOURCE_CONTAINER,
            "pg_dumpall",
            "--username",
            DATABASE_USER,
            "--roles-only",
        ],
        roles_file,
    )

    if _source_database_container_id() != source_database_id:
        raise RuntimeError("Source database container changed during capture")

    if resolve_miniflux_identity() != expected_identity:
        raise RuntimeError("Application configuration changed during capture")

    manifest = {
        "run_id": run_id,
        "source_project": SOURCE_PROJECT,
        "source_container": SOURCE_CONTAINER,
        "database_sha256": database_sha,
        "roles_sha256": roles_sha,
        "status": "captured",
        "source_app_container_id": expected_identity.source_container_id,
        "source_database_container_id": source_database_id,
        "captured_at_utc": datetime.now(UTC).isoformat(),
    }

    manifest_file = directory / "manifest.json"
    with manifest_file.open("x") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(manifest, output, indent=2)

    return {
        "run_id": run_id,
        "status": "captured",
        "database_captured": True,
        "roles_captured": True,
    }


if __name__ == "__main__":
    identity = resolve_miniflux_identity()
    print(json.dumps(capture_failing_state(identity), indent=2))
