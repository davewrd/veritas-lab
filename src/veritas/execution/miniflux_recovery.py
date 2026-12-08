
import os
import time
from dataclasses import dataclass
from urllib.parse import quote

from veritas.execution.credential_experiment import command, compose


@dataclass(frozen=True)
class ReadinessObservation:
    status: str
    reason: str
    attempts: int
    http_status: int | None = None
    probe_exit_code: int | None = None
    container_exit_code: int | None = None


def application_database_url(password: str) -> str:
    encoded = quote(password, safe="")
    return f"postgres://miniflux:{encoded}@db:5432/miniflux?sslmode=disable"


def verify_miniflux_readiness(
    project: str,
    env: dict[str, str],
    password: str,
) -> ReadinessObservation:
    """Verify HTTP readiness within an isolated experimental environment."""

    app_env = {
        **env,
        "VERITAS_DATABASE_URL": application_database_url(password),
        "VERITAS_ADMIN_PASSWORD": os.urandom(24).hex(),
    }

    compose(project, app_env, "up", "-d", "miniflux")

    container = compose(
        project, app_env, "ps", "-q", "miniflux"
    ).decode().strip()

    if not container:
        return ReadinessObservation(
            status="indeterminate",
            reason="container_not_found",
            attempts=0,
        )

    owner = command([
        "docker",
        "inspect",
        "--format",
        '{{index .Config.Labels "com.docker.compose.project"}}',
        container,
    ])

    if owner.returncode != 0 or owner.stdout.decode().strip() != project:
        raise RuntimeError("Unexpected Miniflux container ownership")

    last_http_status = None
    last_probe_exit_code = None

    for attempt in range(1, 16):
        state = command([
            "docker",
            "inspect",
            "--format",
            "{{.State.Status}} {{.State.ExitCode}}",
            container,
        ])

        if state.returncode != 0:
            return ReadinessObservation(
                status="indeterminate",
                reason="container_inspection_failed",
                attempts=attempt,
            )

        parts = state.stdout.decode().strip().split()
        if len(parts) != 2:
            return ReadinessObservation(
                status="indeterminate",
                reason="unexpected_container_state",
                attempts=attempt,
            )

        container_state, exit_code = parts

        if container_state in ("exited", "dead"):
            return ReadinessObservation(
                status="failed",
                reason="application_exited",
                attempts=attempt,
                container_exit_code=int(exit_code),
            )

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
                "--security-opt",
                "no-new-privileges",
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

        last_probe_exit_code = probe.returncode

        if probe.returncode in (125, 126, 127):
            return ReadinessObservation(
                status="indeterminate",
                reason="probe_execution_failed",
                attempts=attempt,
                probe_exit_code=probe.returncode,
            )

        output = probe.stdout.decode().strip()
        last_http_status = (
            int(output)
            if output.isdigit() and len(output) == 3
            else None
        )

        if probe.returncode == 0 and last_http_status == 200:
            return ReadinessObservation(
                status="ready",
                reason="http_200",
                attempts=attempt,
                http_status=200,
                probe_exit_code=0,
            )

        if attempt < 15:
            time.sleep(2)

    return ReadinessObservation(
        status="indeterminate",
        reason="readiness_deadline_exceeded",
        attempts=15,
        http_status=last_http_status,
        probe_exit_code=last_probe_exit_code,
    )
