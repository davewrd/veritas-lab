
from veritas.interpretation import verified_observations


def completed_result():
    return {
        "scope": "database_authentication_contrast_only",
        "experiment_kind": "reconcile_database_credential",
        "control": {
            "status": "completed",
            "baseline_auth": "authentication_rejected",
            "final_auth": "authentication_rejected",
            "initial_users": 1,
            "final_users": 1,
            "cleanup": "completed",
        },
        "treatment": {
            "status": "completed",
            "baseline_auth": "authentication_rejected",
            "final_auth": "authenticated",
            "initial_users": 1,
            "final_users": 1,
            "cleanup": "completed",
        },
    }


def test_supported_database_contrast():
    observations = verified_observations(completed_result())

    assert observations["database_contrast_supported"] is True
    assert observations["miniflux_application_recovery_verified"] is False


def test_cleanup_failure_prevents_accepted_contrast():
    result = completed_result()
    result["treatment"]["cleanup"] = "failed"

    observations = verified_observations(result)

    assert observations["database_contrast_supported"] is False


def test_treatment_authentication_failure_prevents_accepted_contrast():
    result = completed_result()
    result["treatment"]["final_auth"] = "authentication_rejected"

    observations = verified_observations(result)

    assert observations["database_contrast_supported"] is False
