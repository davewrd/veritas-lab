import json
import subprocess
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

SOURCE_CONTAINER = "veritas-failing-miniflux-1"
SOURCE_PROJECT = "veritas-failing"


@dataclass(frozen=True)
class ConfiguredDatabaseIdentity:
    source_project: str
    source_container_id: str
    username: str
    database: str
    hostname: str
    password: str = field(repr=False)


def resolve_miniflux_identity() -> ConfiguredDatabaseIdentity:
    """Resolve the existing lab application's configured identity.

    This function is trusted infrastructure code. Never expose its
    return value directly to an agent tool or model.
    """

    result = subprocess.run(
        ["docker", "inspect", SOURCE_CONTAINER],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError("Unable to inspect configured application")

    try:
        inspected = json.loads(result.stdout)
        if len(inspected) != 1:
            raise ValueError("Unexpected inspect result")

        container = inspected[0]
        labels = container["Config"]["Labels"]

        if labels.get("com.docker.compose.project") != SOURCE_PROJECT:
            raise ValueError("Unexpected application ownership")

        if labels.get("com.docker.compose.service") != "miniflux":
            raise ValueError("Unexpected application service")

        entries = container["Config"]["Env"]
        matches = [
            entry.removeprefix("DATABASE_URL=")
            for entry in entries
            if entry.startswith("DATABASE_URL=")
        ]

        if len(matches) != 1:
            raise ValueError("Expected one database configuration")

        url = urlsplit(matches[0])

        if (
            url.scheme not in ("postgres", "postgresql")
            or unquote(url.username or "") != "miniflux"
            or url.hostname != "db"
            or url.path != "/miniflux"
            or url.password is None
        ):
            raise ValueError("Unexpected database identity configuration")

        return ConfiguredDatabaseIdentity(
            source_project=SOURCE_PROJECT,
            source_container_id=container["Id"],
            username=unquote(url.username),
            database=url.path.removeprefix("/"),
            hostname=url.hostname,
            password=unquote(url.password),
        )

    except (KeyError, TypeError, ValueError, IndexError):
        # Don't include the original exception: it may contain a URL.
        raise RuntimeError(
            "Application database identity configuration is invalid"
        ) from None
