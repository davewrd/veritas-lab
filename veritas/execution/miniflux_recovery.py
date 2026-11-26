import os
import time
from urllib.parse import quote

from veritas.execution.credential_experiment import (
    command,
    compose,
)


def application_database_url(password: str) -> str:
    """Build the experimental application's database URL."""
    encoded = quote(password, safe="")
    return f"postgres://miniflux:{encoded}@db@5432/miniflux?sslmode=disable"


def verify_miniflux_readiness(
    project: str,
    env: dict[str, str],
    password: str,
) -> str:
    """Start disposable Miniflux and verify its HTTP health endpoint."""

    app_env = {
        **env,
        "VERITAS_DATABASE_URL": application_database_url(password),
        "VERITAS_ADMIN_PASSWORD": os.urandom(24).hex(),
    }

    compose(project, app_env, "up", "-d", "miniflux")

    container = (
        compose(
            project,
            app_env,
            "ps",
            "-q",
            "miniflux",
        )
        .decode()
        .strip()
    )

    if not container:
        return "indeterminate"

    # Never start an application that is not owned by this experiment.
    owner = command(
        [
            "docker",
            "inspect",
            "--format",
            '{{index .Config.Labels "com.docker.compose.project"}}',
            container,
        ]
    )

    if owner.returncode != 0 or owner.stdout.decode().strip() != project:
        raise RuntimeError("Unexpected Miniflux container ownership")

    for _ in range(15):
        state = command(
            [
                "docker",
                "inspect",
                "--format",
                "{{.State.Status}}",
                container,
            ]
        )

        if state.returncode != 0:
            return "indeterminate"

        if state.stdout.strip() == b"exited":
            return "failed"

        # Probe from the SAME isolated experiment network.
        probe = command(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                f"{project}_experiment",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security_opt",
                "no-new_privileges",
                "curlimages/curl:8.11.1",
                "--silent",
                "--show-error",
                "--max-time",
                "5",
                "--output",
                "/dev/null",
                "--write-out",
                "%{http_code}",
                "http://miniflux:8080/healthcheck",
            ],
            timeout=20,
        )

        if probe.returncode == 0 and probe.stdout.strip() == b"200":
            return "ready"

        time.sleep(2)

    return "indeterminate"
