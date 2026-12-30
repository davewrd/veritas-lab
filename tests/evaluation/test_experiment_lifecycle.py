"""Qualification of experimental lifecycle orchestration."""

from dataclasses import dataclass, replace
from unittest.mock import Mock

import pytest

from veritas.evaluation.lifecycle import EnvironmentVerification
from veritas.evaluation.runner import (
    InvalidExperimentError,
    run_trial,
)
from veritas.evaluation.suites.paperless.cases import HEALTHY_CASE


@dataclass(frozen=True)
class StubTrial:
    verification: EnvironmentVerification | None = None


class RecordingLifecycle:
    """Record experimental lifecycle operations for verification."""

    def __init__(self, *, valid: bool = True) -> None:
        self.valid = valid
        self.operations: list[str] = []

    def prepare(self) -> None:
        self.operations.append("prepare")

    def verify(self) -> EnvironmentVerification:
        self.operations.append("verify")

        return EnvironmentVerification(
            valid=self.valid, rationale="Experimental verification result."
        )

    def reset(self) -> None:
        self.operations.append("reset")


def test_valid_experiment_executes_investigation(monkeypatch):
    lifecycle = RecordingLifecycle()

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    execute = Mock(return_value=StubTrial())

    monkeypatch.setattr(
        "veritas.evaluation.runner._execute_trial",
        execute,
    )

    result = run_trial(case=case, model=Mock())

    assert result.verification is not None
    assert result.verification.valid is True

    execute.assert_called_once()

    assert lifecycle.operations == [
        "prepare",
        "verify",
        "reset",
    ]


def test_invalid_experiment_prevents_investigation(monkeypatch):
    lifecycle = RecordingLifecycle(valid=False)

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    execute = Mock()

    monkeypatch.setattr(
        "veritas.evaluation.runner._execute_trial",
        execute,
    )

    with pytest.raises(InvalidExperimentError):
        run_trial(
            case=case,
            model=Mock(),
        )

    execute.assert_not_called()

    assert lifecycle.operations == [
        "prepare",
        "verify",
        "reset",
    ]


def test_investigation_failure_still_resets_environment(monkeypatch):
    lifecycle = RecordingLifecycle()

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    execute = Mock(side_effect=RuntimeError("Investigation failed"))

    monkeypatch.setattr(
        "veritas.evaluation.runner._execute_trial",
        execute,
    )

    with pytest.raises(RuntimeError, match="Investigation failed"):
        run_trial(
            case=case,
            model=Mock(),
        )

    assert lifecycle.operations == [
        "prepare",
        "verify",
        "reset",
    ]


def test_each_trial_receives_fresh_lifecycle(monkeypatch):
    lifecycles = []

    def factory():
        lifecycle = RecordingLifecycle()
        lifecycles.append(lifecycle)
        return lifecycle

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=factory,
    )

    monkeypatch.setattr(
        "veritas.evaluation.runner._execute_trial",
        Mock(return_value=StubTrial()),
    )

    for _ in range(2):
        run_trial(
            case=case,
            model=Mock(),
        )

    assert len(lifecycles) == 2
    assert lifecycles[0] is not lifecycles[1]

    assert all(
        lifecycle.operations == ["prepare", "verify", "reset"]
        for lifecycle in lifecycles
    )


def test_cleanup_preserves_investigation_failure(monkeypatch):
    lifecycle = RecordingLifecycle()

    lifecycle.reset = Mock(side_effect=RuntimeError("Cleanup failed"))

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    monkeypatch.setattr(
        "veritas.evaluation.runner._execute_trial",
        Mock(side_effect=ValueError("Investigation failed")),
    )

    with pytest.raises(ExceptionGroup) as exc:
        run_trial(
            case=case,
            model=Mock(),
        )

    errors = exc.value.exceptions

    assert len(errors) == 2
    assert isinstance(errors[0], ValueError)
    assert isinstance(errors[1], RuntimeError)
    assert str(errors[0]) == "Investigation failed"
    assert str(errors[1]) == "Cleanup failed"

    lifecycle.reset.assert_called_once()


def test_cleanup_failure_preserves_completed_trial(monkeypatch):
    lifecycle = RecordingLifecycle()

    lifecycle.reset = Mock(side_effect=RuntimeError("Cleanup failed"))

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    monkeypatch.setattr(
        "veritas.evaluation.runner._execute_trial",
        Mock(return_value=StubTrial()),
    )

    attempts = []

    with pytest.raises(RuntimeError, match="Cleanup failed"):
        run_trial(
            case=case,
            model=Mock(),
            attempt_observer=attempts.append,
        )

    assert len(attempts) == 1

    attempt = attempts[0]

    assert attempt.trial is not None
    assert attempt.verification.valid is True
    assert attempt.error_type is None
    assert attempt.cleanup_error_type == "RuntimeError"


def test_invalid_experiment_is_recorded():
    lifecycle = RecordingLifecycle(valid=False)

    case = replace(
        HEALTHY_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    attempts = []

    with pytest.raises(InvalidExperimentError):
        run_trial(
            case=case,
            model=Mock(),
            attempt_observer=attempts.append,
        )

    assert len(attempts) == 1

    attempt = attempts[0]

    assert attempt.trial is None
    assert attempt.verification.valid is False
    assert attempt.error_type == "InvalidExperimentError"
    assert attempt.cleanup_error_type is None
