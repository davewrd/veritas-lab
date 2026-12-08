from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentAssessment:
    """Deterministic findings from a database authentication experiment."""

    checks: dict[str, bool]
    reproduction_valid: bool
    authentication_contrast_supported: bool
    user_counts_preserved: bool
    cleanup_completed: bool
    overall_verified: bool
    application_recovery_supported: bool


def assess_experiment(result: dict[str, Any]) -> ExperimentAssessment:
    """Assess recorded outcomes without invoking external systems."""

    control = result["control"]
    treatment = result["treatment"]

    checks = {
        "control_completed": control["status"] == "completed",
        "treatment_completed": treatment["status"] == "completed",
        "control_baseline_rejected": (
            control.get("baseline_auth") == "authentication_rejected"
        ),
        "treatment_baseline_rejected": (
            treatment.get("baseline_auth") == "authentication_rejected"
        ),
        "control_remained_rejected": (
            control.get("final_auth") == "authentication_rejected"
        ),
        "treatment_authenticated": (treatment.get("final_auth") == "authenticated"),
        "control_user_count_preserved": (
            type(control.get("initial_users")) is int
            and type(control.get("final_users")) is int
            and control["initial_users"] == control["final_users"]
        ),
        "treatment_user_count_preserved": (
            type(treatment.get("initial_users")) is int
            and type(treatment.get("final_users")) is int
            and treatment["initial_users"] == treatment["final_users"]
        ),
        "control_cleanup_completed": (control.get("cleanup") == "completed"),
        "treatment_cleanup_completed": (treatment.get("cleanup") == "completed"),
    }

    reproduction_valid = all(
        checks[name]
        for name in (
            "control_completed",
            "treatment_completed",
            "control_baseline_rejected",
            "treatment_baseline_rejected",
        )
    )

    authentication_contrast_supported = (
        reproduction_valid
        and checks["control_remained_rejected"]
        and checks["treatment_authenticated"]
    )

    user_counts_preserved = (
        checks["control_user_count_preserved"]
        and checks["treatment_user_count_preserved"]
    )

    cleanup_completed = (
        checks["control_cleanup_completed"] and checks["treatment_cleanup_completed"]
    )

    application_recovery_supported = (
        reproduction_valid
        and authentication_contrast_supported
        and control.get("application_readiness") == "failed"
        and control.get("application_diagnostics", {}).get("reason")
        == "application_exited"
        and treatment.get("application_readiness") == "ready"
        and treatment.get("application_diagnostics", {}).get("reason") == "http_200"
    )

    return ExperimentAssessment(
        checks=checks,
        reproduction_valid=reproduction_valid,
        authentication_contrast_supported=authentication_contrast_supported,
        user_counts_preserved=user_counts_preserved,
        cleanup_completed=cleanup_completed,
        overall_verified=all(checks.values()),
        application_recovery_supported=application_recovery_supported,
    )
