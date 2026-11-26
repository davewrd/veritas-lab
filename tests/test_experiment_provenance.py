import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veritas.execution import credential_experiment


def test_executor_rejects_capture_from_different_application(
    monkeypatch,
    tmp_path,
):
    capture = tmp_path / "capture"
    capture.mkdir()

    (capture / "manifest.json").write_text(
        json.dumps(
            {
                "source_app_container_id": "old-app-container",
            }
        )
    )

    monkeypatch.setattr(
        credential_experiment,
        "load_capture",
        lambda capture_id: capture,
    )

    run_arm = Mock()

    monkeypatch.setattr(
        credential_experiment,
        "run_arm",
        run_arm,
    )

    proposal = SimpleNamespace(
        kind="reconcile_database_credential",
    )

    with pytest.raises(
        RuntimeError,
        match="Experiment capture does not match",
    ):
        credential_experiment.execute_experiment(
            proposal,
            capture_id="test-capture",
            password="synthetic-test-password",
            source_app_container_id="current-app-container",
        )

    # No control or treatment environment may be provisioned.
    run_arm.assert_not_called()
