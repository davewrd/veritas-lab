from veritas.domain.assessment import assess_experiment


def successful_result():
    return {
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


def test_successful_experiment_assessment():
    assessment = assess_experiment(successful_result())

    assert assessment.reproduction_valid is True
    assert assessment.authentication_contrast_supported is True
    assert assessment.user_counts_preserved is True
    assert assessment.cleanup_completed is True
    assert assessment.overall_verified is True


def test_cleanup_failure_does_not_erase_authentication_finding():
    result = successful_result()
    result["treatment"]["cleanup"] = "failed"

    assessment = assess_experiment(result)

    assert assessment.authentication_contrast_supported is True
    assert assessment.cleanup_completed is False
    assert assessment.overall_verified is False


def test_treatment_already_authenticated_invalidates_reproduction():
    result = successful_result()
    result["treatment"]["baseline_auth"] = "authenticated"

    assessment = assess_experiment(result)

    assert assessment.reproduction_valid is False
    assert assessment.authentication_contrast_supported is False
    assert assessment.overall_verified is False


def test_changed_user_count_fails_preservation():
    result = successful_result()
    result["treatment"]["final_users"] = 2

    assessment = assess_experiment(result)

    assert assessment.user_counts_preserved is False
    assert assessment.overall_verified is False


def test_boolean_is_not_accepted_as_user_count():
    result = successful_result()
    result["control"]["initial_users"] = True
    result["control"]["final_users"] = True

    assessment = assess_experiment(result)

    assert assessment.user_counts_preserved is False
    assert assessment.overall_verified is False



def test_application_recovery_supported():
    result = successful_result()

    result["control"]["application_readiness"] = "failed"
    result["control"]["application_diagnostics"] = {
        "reason": "application_exited",
    }

    result["treatment"]["application_readiness"] = "ready"
    result["treatment"]["application_diagnostics"] = {
        "reason": "http_200",
    }

    assessment = assess_experiment(result)

    assert assessment.application_recovery_supported is True


def test_application_recovery_not_supported_when_control_probe_failed():
    result = successful_result()

    result["control"]["application_readiness"] = "indeterminate"
    result["control"]["application_diagnostics"] = {
        "reason": "probe_execution_failed",
    }

    result["treatment"]["application_readiness"] = "ready"
    result["treatment"]["application_diagnostics"] = {
        "reason": "http_200",
    }

    assessment = assess_experiment(result)

    assert assessment.application_recovery_supported is False


def test_application_recovery_requires_treatment_readiness():
    result = successful_result()
    result["control"]["application_readiness"] = "failed"
    result["treatment"]["application_readiness"] = "indeterminate"

    assessment = assess_experiment(result)

    assert assessment.application_recovery_supported is False
