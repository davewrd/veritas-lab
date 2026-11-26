import json
import re
import subprocess

from langchain.tools import tool

ALLOWED_ENVIRONMENTS = {"veritas-good", "veritas-failing"}
ALLOWED_SERVICES = {"db", "miniflux"}

SECRET_PATTERNS = (
    re.compile(r"postgres(?:ql)?://[^\s\"']+", re.IGNORECASE),
    re.compile(r"(?i)(password\s*[=:]\s*)[^\s,;]+"),
)


def _docker(*args: str) -> str:
    """Run only caller constructed Docker read operations"""
    result = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Docker read failed (exit {result.returncode})")
    return result.stdout + result.stderr


def _validate_environment(environment: str) -> None:
    if environment not in ALLOWED_ENVIRONMENTS:
        raise ValueError("environment is outside the lab scope")


def _containers(environment: str, service: str | None = None):
    _validate_environment(environment)

    args = [
        "ps",
        "--all",
        "--filter",
        f"label=com.docker.compose.project={environment}",
        "--format",
        "{{json .}}",
    ]

    if service is not None:
        if service not in ALLOWED_SERVICES:
            raise ValueError("Service is outside the lab scope")
        args[2:2] = ["--filter", f"label=com.docker.compose.service={service}"]

    output = _docker(*args)
    return [json.loads(line) for line in output.splitlines() if line]


@tool
def inspect_services(environment: str) -> str:
    """List Docker service status in an allowed VERITAS environment.

    Environment must be veritas-good or veritas-failing.
    Returns service names, images and status only.
    """
    try:
        rows = _containers(environment)
        return json.dumps(
            [
                {
                    "name": row["Names"],
                    "image": row["Image"],
                    "status": row["Status"],
                }
                for row in rows
            ]
        )
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return json.dumps({"error": str(exc)})


@tool
def read_service_logs(environment: str, service: str) -> str:
    """Read the last 40 log lines of an allowed lab service.

    Environment must be veritas-good or veritas-failing.
    Service must be db or miniflux.
    """
    try:
        rows = _containers(environment, service)
        if len(rows) != 1:
            return json.dumps(
                {
                    "error": "Expected exactly one matching service container",
                    "matches": len(rows),
                }
            )

        output = _docker("logs", "--tail", "40", "--timestamps", rows[0]["Names"])
        for pattern in SECRET_PATTERNS:
            output = pattern.sub("[REDACTED]", output)

        return json.dumps(
            {
                "environment": environment,
                "service": service,
                "logs": output[:8080],
            }
        )
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        return json.dumps({"error": str(exc)})
