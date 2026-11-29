from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veritas.execution import miniflux_lab


def test_capture_rejects_changed_application_identity(
    monkeypatch,
    tmp_path,
):
    original = SimpleNamespace(
        source_project="veritas-failing",
        source_container_id="original-app-container",
    )

    changed = SimpleNamespace(
        source_project="veritas-failing",
        source_container_id="replacement-app-container",
    )

    # First check succeeds; second detects changed identity.
    resolve_identity = Mock(side_effect=[original, changed])

    monkeypatch.setattr(
        miniflux_lab,
        "resolve_miniflux_identity",
        resolve_identity,
    )

    monkeypatch.setattr(
        miniflux_lab,
        "PRIVATE_ROOT",
        tmp_path / "private",
    )

    monkeypatch.setattr(
        miniflux_lab.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            stdout="veritas-failing\n",
        ),
    )

    monkeypatch.setattr(
        miniflux_lab,
        "_source_database_container_id",
        lambda: "original-db-container",
    )

    capture_command = Mock(return_value="test-sha256")

    monkeypatch.setattr(
        miniflux_lab,
        "_capture_command",
        capture_command,
    )

    with pytest.raises(
        RuntimeError,
        match="Application configuration changed during capture",
    ):
        miniflux_lab.capture_failing_state(original)

    assert resolve_identity.call_count == 2
    assert capture_command.call_count == 2

    # A rejected capture must not be marked as completed.
    assert not list((tmp_path / "private").glob("*/manifest.json"))
