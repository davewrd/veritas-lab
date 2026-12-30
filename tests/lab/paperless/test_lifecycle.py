"""Qualification of Paperless experimental conditions."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from veritas.adapters.docker.collector import DockerCollector
from veritas.lab.paperless import lifecycle
from veritas.lab.paperless.lifecycle import (
    PaperlessExperimentConfig,
    PaperlessExperimentLifecycle,
)
from veritas.lab.paperless.observations import (
    PaperlessOperationalSnapshot,
)
from veritas.lab.paperless.verification import (
    FunctionalVerification,
)


def _build_lifecycle(tmp_path, scenario):
    intake = tmp_path / "consume"
    intake.mkdir()

    token = tmp_path / "verifier.token"
    token.write_text("synthetic-test-token")

    return PaperlessExperimentLifecycle(
        config=PaperlessExperimentConfig(
            scenario=scenario,
            intake_directory=intake,
            token_path=token,
        ),
        collector=Mock(spec=DockerCollector),
    )


def _snapshot(
    *,
    consumers=1,
    files=0,
    health="healthy",
    broker="running",
):
    return PaperlessOperationalSnapshot(
        webserver_container_id="a" * 64,
        broker_container_id="b" * 64,
        webserver_status="running",
        webserver_health=health,
        broker_status=broker,
        consumer_count=consumers,
        intake_file_count=files,
    )


@pytest.mark.parametrize(
    "field",
    [
        "webserver_container_id",
        "broker_container_id",
    ],
)
def test_container_replacement_invalidates_experiment(
    monkeypatch,
    tmp_path,
    field,
):
    experiment = _build_lifecycle(tmp_path, "healthy")

    initial = _snapshot()
    changed = replace(initial, **{field: "c" * 64})

    monkeypatch.setattr(
        lifecycle,
        "capture_operational_snapshot",
        Mock(side_effect=[initial, changed]),
    )

    monkeypatch.setattr(
        lifecycle,
        "verify_ingestion",
        Mock(
            return_value=FunctionalVerification(
                probe_id="synthetic-probe",
                status="passed",
                submission_confirmed=True,
                duration_seconds=1.0,
                rationale="Document successfully ingested.",
            )
        ),
    )

    experiment.prepare()
    result = experiment.verify()

    assert result.valid is False
    assert "identity changed" in result.rationale

    experiment.reset()


@pytest.mark.parametrize(
    ("scenario", "consumers", "status", "pending", "expected"),
    [
        ("healthy", 1, "passed", False, True),
        ("healthy", 1, "failed", True, False),
        ("healthy", 1, "late", False, False),
        ("healthy", 1, "inconclusive", False, False),
        ("consumer_disabled", 0, "failed", True, True),
        ("consumer_disabled", 0, "passed", False, False),
        ("consumer_disabled", 0, "failed", False, False),
        ("consumer_disabled", 0, "late", False, False),
        ("consumer_disabled", 0, "inconclusive", True, False),
    ],
)
def test_experimental_validity(
    monkeypatch,
    tmp_path,
    scenario,
    consumers,
    status,
    pending,
    expected,
):
    experiment = _build_lifecycle(tmp_path, scenario)

    capture = Mock(
        side_effect=[
            _snapshot(consumers=consumers),
            _snapshot(
                consumers=consumers,
                files=int(pending),
            ),
        ]
    )

    monkeypatch.setattr(
        lifecycle,
        "capture_operational_snapshot",
        capture,
    )

    def verify(*, probe, intake_directory, **kwargs):
        if pending:
            path = intake_directory / probe.filename
            path.write_text(probe.content)

        return FunctionalVerification(
            probe_id=probe.marker,
            status=status,
            submission_confirmed=True,
            duration_seconds=1.0,
            rationale="Synthetic verification result.",
        )

    monkeypatch.setattr(
        lifecycle,
        "verify_ingestion",
        verify,
    )

    experiment.prepare()
    result = experiment.verify()

    assert result.valid is expected
    assert capture.call_count == 2

    measurements = result.measurements

    assert measurements["scenario"] == scenario
    assert measurements["initial_snapshot"]["consumer_count"] == consumers
    assert measurements["final_snapshot"]["intake_file_count"] == int(pending)
    assert measurements["functional_verification"]["status"] == status
    assert "synthetic-test-token" not in str(measurements)

    experiment.reset()

    assert not list((tmp_path / "consume").iterdir())


@pytest.mark.parametrize(
    ("scenario", "snapshot"),
    [
        ("healthy", _snapshot(consumers=0)),
        ("healthy", _snapshot(files=3)),
        ("healthy", _snapshot(health="unhealthy")),
        ("healthy", _snapshot(broker="exited")),
        ("consumer_disabled", _snapshot(consumers=1)),
    ],
)
def test_invalid_infrastructure_prevents_submission(
    monkeypatch,
    tmp_path,
    scenario,
    snapshot,
):
    experiment = _build_lifecycle(tmp_path, scenario)

    monkeypatch.setattr(
        lifecycle,
        "capture_operational_snapshot",
        Mock(return_value=snapshot),
    )

    verify = Mock()

    monkeypatch.setattr(
        lifecycle,
        "verify_ingestion",
        verify,
    )

    experiment.prepare()
    result = experiment.verify()

    assert result.valid is False

    verify.assert_not_called()

    experiment.reset()
