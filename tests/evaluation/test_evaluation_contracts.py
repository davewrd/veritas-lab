"""Qualification of trusted evaluation contracts."""

import pytest

from veritas.evaluation.contracts import EvidenceMeasurement


@pytest.mark.parametrize(
    "status",
    ["observed", "unavailable", "error"],
)
def test_valid_evidence_measurement_is_accepted(status):
    measurement = EvidenceMeasurement(
        capability="inspect_processes",
        target="webserver",
        status=status,
    )

    assert measurement.status == status


@pytest.mark.parametrize("capability", ["", "   "])
def test_blank_measurement_capability_is_rejected(capability):
    with pytest.raises(
        ValueError,
        match="Measurement capability is required",
    ):
        EvidenceMeasurement(
            capability=capability,
            target="webserver",
        )


@pytest.mark.parametrize("target", ["", "   "])
def test_blank_measurement_target_is_rejected(target):
    with pytest.raises(
        ValueError,
        match="Measurement target is required",
    ):
        EvidenceMeasurement(
            capability="inspect_processes",
            target=target,
        )


def test_invalid_measurement_status_is_rejected():
    with pytest.raises(
        ValueError,
        match="Invalid measurement status",
    ):
        EvidenceMeasurement(
            capability="inspect_processes",
            target="webserver",
            status="invalid",
        )
