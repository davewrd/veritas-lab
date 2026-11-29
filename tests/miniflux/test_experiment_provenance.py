import json
from dataclasses import dataclass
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


def test_progress_callback_failure_does_not_interrupt_execution(
    monkeypatch,
    tmp_path,
    caplog,
):
    monkeypatch.setattr(
        credential_experiment,
        "ensure_unused",
        Mock(),
    )

    monkeypatch.setattr(
        credential_experiment,
        "start_database",
        Mock(return_value="experiment-container"),
    )

    monkeypatch.setattr(
        credential_experiment,
        "authenticate",
        Mock(
            side_effect=[
                "authentication_rejected",
                "authenticated",
            ]
        ),
    )

    monkeypatch.setattr(
        credential_experiment,
        "user_count",
        Mock(return_value=5),
    )

    monkeypatch.setattr(
        credential_experiment,
        "require_experiment_owner",
        Mock(),
    )

    reconcile = Mock()

    monkeypatch.setattr(
        credential_experiment,
        "reconcile",
        reconcile,
    )

    cleanup = Mock()

    monkeypatch.setattr(
        credential_experiment,
        "compose",
        cleanup,
    )

    @dataclass
    class Readiness:
        status: str = "ready"

    monkeypatch.setattr(
        "veritas.execution.miniflux_recovery.verify_miniflux_readiness",
        Mock(return_value=Readiness()),
    )

    progress = Mock(side_effect=RuntimeError("sensitive-callback-error"))

    result = credential_experiment.run_arm(
        tmp_path,
        "synthetic-test-password",
        treatment=True,
        progress=progress,
    )

    assert result["status"] == "completed"
    assert result["cleanup"] == "completed"
    assert result["final_auth"] == "authenticated"
    assert result["application_readiness"] == "ready"

    reconcile.assert_called_once()
    cleanup.assert_called_once()
    progress.assert_called()

    assert "Experiment progress callback failed" in caplog.text
    assert "sensitive-callback-error" not in caplog.text
    assert "synthetic-test-password" not in caplog.text
