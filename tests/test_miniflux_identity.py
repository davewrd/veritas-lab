import json
from unittest.mock import patch

import pytest

from veritas.execution.miniflux_identity import (
    resolve_miniflux_identity,
)


def fake_inspect(database_url: str, project: str = "veritas-failing"):
    return [
        {
            "Id": "test-container-id",
            "Config": {
                "Labels": {
                    "com.docker.compose.project": project,
                    "com.docker.compose.service": "miniflux",
                },
                "Env": [
                    f"DATABASE_URL={database_url}",
                    "RUN_MIGRATIONS=1",
                ],
            },
        }
    ]


def mock_result(payload):
    from subprocess import CompletedProcess

    return CompletedProcess(
        args=["docker", "inspect"],
        returncode=0,
        stdout=json.dumps(payload),
        stderr="",
    )


def test_resolves_existing_configured_credential():
    url = "postgres://miniflux:configured-password-b@db/miniflux?sslmode=disable"

    with patch(
        "veritas.execution.miniflux_identity.subprocess.run",
        return_value=mock_result(fake_inspect(url)),
    ):
        identity = resolve_miniflux_identity()

    assert identity.password == "configured-password-b"
    assert identity.username == "miniflux"
    assert identity.database == "miniflux"
    assert identity.hostname == "db"

    # Prevent accidental disclosure through debug representation.
    assert "configured-password-b" not in repr(identity)


def test_rejects_unapproved_source():
    url = "postgres://miniflux:password@db/miniflux"

    with (
        patch(
            "veritas.execution.miniflux_identity.subprocess.run",
            return_value=mock_result(fake_inspect(url, project="some-other-project")),
        ),
        pytest.raises(RuntimeError),
    ):
        resolve_miniflux_identity()


def test_rejects_unexpected_database_target():
    url = "postgres://miniflux:password@unapproved-host/miniflux"

    with (
        patch(
            "veritas.execution.miniflux_identity.subprocess.run",
            return_value=mock_result(fake_inspect(url)),
        ),
        pytest.raises(RuntimeError),
    ):
        resolve_miniflux_identity()
