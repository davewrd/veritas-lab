import json
import os
import subprocess
from urllib.parse import unquote, urlsplit

from langchain_core.tools import tool

from veritas.docker_tools import _containers

NETWORKS = {
    "veritas-good": "veritas-good_default",
    "veritas-failing": "veritas-failing_default",
}


def _configured_database_url(environment: str) -> str:
    containers = _containers(environment, "miniflux")

    if len(containers) != 1:
        raise RuntimeError("Expected exactly one Miniflux container")

    result = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{json .Config.Env}}",
            containers[0]["Names"],
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )

    variables = json.loads(result.stdout)

    for variable in variables:
        if variable.startswith("DATABASE_URL="):
            return variable.split("=", 1)[1]

    raise RuntimeError("Database URL unavailable")


@tool
def check_database_authentication(environment: str) -> str:
    """Check whether miniflux's configured database credentials work.

    Only supports veritas-good and veritas-failing.
    Does not return passwords, connection URLs or raw database output.
    Does not modify application data.
    """
    if environment not in NETWORKS:
        return json.dumps({"error": "Environment not allowed"})

    try:
        url = urlsplit(_configured_database_url(environment))

        if (
            url.scheme not in ("postgres", "postgresql")
            or url.hostname != "db"
            or url.port not in (None, 5432)
            or not url.username
            or url.password is None
            or url.path != "/miniflux"
        ):
            return json.dumps(
                {
                    "environment": environment,
                    "result": "unsupported_configuration",
                }
            )

        password = unquote(url.password)
        username = unquote(url.username)

        process_env = {
            **os.environ,
            "PGPASSWORD": password,
        }

        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                NETWORKS[environment],
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--env",
                "PGPASSWORD",
                "postgres:17",
                "psql",
                "--no-password",
                "--host",
                "db",
                "--username",
                username,
                "--dbname",
                "miniflux",
                "--tuples-only",
                "--no-align",
                "--command",
                "SELECT 1",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=process_env,
        )

        if result.returncode == 0 and result.stdout.strip() == "1":
            status = "authenticated"
        elif "password authentication failed" in result.stderr.lower():
            status = "authentication_rejected"
        else:
            status = "indeterminate"

        return json.dumps(
            {
                "environment": environment,
                "check": "configured_database_authentication",
                "result": status,
                "credential_disclosed": False,
            }
        )
    except (
        ValueError,
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
    ):
        return json.dumps(
            {
                "environment": environment,
                "check": "configured_database_authentication",
                "result": "indeterminate",
                "credential_disclosed": False,
            }
        )
