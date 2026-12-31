"""Qualification of Docker bind mount verification."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from veritas.adapters.docker.collector import (
    DockerCollector,
    DockerObservationError,
    DockerServiceBinding,
)


@pytest.mark.parametrize(
    ("platform", "actual_source", "expected_valid"),
    [
        ("darwin", "/Users/example/consume", True),
        ("darwin", "/host_mnt/Users/example/consume", True),
        ("darwin", "/host_mnt/Users/wrong/consume", False),
        ("linux", "/Users/example/consume", True),
        ("linux", "/host_mnt/Users/example/consume", False),
        ("linux", "/different/directory", False),
    ],
)
def test_verify_bind_mount(
    monkeypatch,
    platform,
    actual_source,
    expected_valid,
):
    monkeypatch.setattr(
        "veritas.adapters.docker.collector.sys.platform",
        platform,
    )

    collector = Mock(spec=DockerCollector)
    collector._run.return_value = json.dumps(actual_source)

    binding = DockerServiceBinding(
        service="example",
        project="example-project",
        container_id="a" * 64,
        image="example:1.0",
    )

    arguments = {
        "binding": binding,
        "source": Path("/Users/example/consume"),
        "destination": "/app/consume",
    }

    if expected_valid:
        DockerCollector.verify_bind_mount(collector, **arguments)
    else:
        with pytest.raises(DockerObservationError):
            DockerCollector.verify_bind_mount(collector, **arguments)

    collector._inspect_identity.assert_called_once_with(binding)
