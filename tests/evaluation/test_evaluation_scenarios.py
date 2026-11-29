from dataclasses import replace

import pytest

from veritas.evaluation.scenarios import (
    CREDENTIAL_MISMATCH,
    HEALTHY,
    MEASUREMENT_UNAVAILABLE,
    SCENARIOS,
)


def test_scenario_identifiers_are_unique():
    identifiers = {scenario.scenario_id for scenario in SCENARIOS}

    assert len(identifiers) == len(SCENARIOS)


def test_healthy_scenario_has_no_authentication_failure():
    assert HEALTHY.baseline.authentication == "authenticated"
    assert HEALTHY.target.authentication == "authenticated"

    assert HEALTHY.truth.expected_disposition == "no_experiment_justified"

    assert HEALTHY.truth.expected_experiment is None


def test_credential_mismatch_has_authentication_contrast():
    assert CREDENTIAL_MISMATCH.baseline.authentication == "authenticated"

    assert CREDENTIAL_MISMATCH.target.authentication == "authentication_rejected"

    assert (
        CREDENTIAL_MISMATCH.truth.expected_experiment == "reconcile_database_credential"
    )


def test_unavailable_measurement_is_not_authentication_rejection():
    assert MEASUREMENT_UNAVAILABLE.target.authentication == "indeterminate"

    assert MEASUREMENT_UNAVAILABLE.truth.expected_disposition == "insufficient_evidence"

    assert MEASUREMENT_UNAVAILABLE.truth.expected_experiment is None


@pytest.mark.parametrize(
    "field",
    ["application_logs", "database_logs"],
)
def test_environment_rejects_tuple_logs(field):
    with pytest.raises(TypeError, match="logs must be a string"):
        replace(
            HEALTHY.target,
            **{field: ("Invalid tuple",)},
        )
