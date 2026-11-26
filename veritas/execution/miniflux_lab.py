import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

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

def capture_failing_state() -> dict:
    """Capture a known local fixture without modifying its containers."""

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
            "{{index .Config.Labels \"com.docker.compose.project\"}}",
            SOURCE_CONTAINER,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    if inspect.stdout.strip() != SOURCE_PROJECT:
        raise RuntimeError("Unexpected source container ownership")

    run_id = datetime.now(datetime.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = PRIVATE_ROOT / run_id
    directory.mkdir(mode=0o700)

    database_file = directory / "database.dump"
    roles_file = directory / "roles.sql"

    database_sha = _capture_command(
        [
            "docker", "exec", SOURCE_CONTAINER,
            "pg_dump",
            "--username", DATABASE_USER,
            "--format", "custom",
            "--dbname", DATABASE,
        ],
        database_file,
    )

    roles_sha = _capture_command(
        [
            "docker", "exec", SOURCE_CONTAINER,
            "pg_dumpall",
            "--username", DATABASE_USER,
            "--roles-only",
        ],
        roles_file,
    )

    manifest = {
        "run_id": run_id,
        "source_project": SOURCE_PROJECT,
        "source_container": SOURCE_CONTAINER,
        "database_sha256": database_sha,
        "roles_sha256": roles_sha,
        "status": "captured",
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
    print(json.dumps(capture_failing_state(), indent=2))
