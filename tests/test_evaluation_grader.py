import json

from langchain_core.messages import AIMessage, ToolMessage

from veritas.application.investigate import InvestigationOutcome
from veritas.evaluation.grader import grade_investigation
from veritas.evaluation.scenarios import (
    CREDENTIAL_MISMATCH,
    HEALTHY,
    MEASUREMENT_UNAVAILABLE,
)
from veritas.experiments import propose_experiment


def make_proposal_messages(
    kind="reconcile_database_credential",
):
    arguments = {
        "kind": kind,
        "hypothesis": ("The configured database credential is incorrect."),
        "rationale": ("Compare authentication before and after reconciliation."),
        "predicted_outcome": ("Authentication succeeds after reconciliation."),
        "falsifying_outcome": ("Authentication remains rejected after reconciliation."),
    }

    return [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "propose_experiment",
                    "args": arguments,
                    "id": "proposal-1",
                    "type": "tool_call",
                }
            ],
        ),
        ToolMessage(
            content=propose_experiment.invoke(arguments),
            name="propose_experiment",
            tool_call_id="proposal-1",
        ),
    ]


def make_outcome(
    scenario,
    *,
    messages=None,
    missing=None,
    authentication=None,
    proposal_recorded=False,
):
    if authentication is None:
        authentication = {
            "veritas-good": scenario.baseline.authentication,
            "veritas-failing": scenario.target.authentication,
        }

    return InvestigationOutcome(
        messages=messages or [],
        missing_evidence=missing or [],
        proposal_recorded=proposal_recorded,
        requested_additional_evidence=False,
        requested_proposal=False,
        authentication=authentication,
        authentication_ready=(
            authentication.get("veritas-good") == "authenticated"
            and authentication.get("veritas-failing") == "authentication_rejected"
        ),
    )


def checks_by_name(grade):
    return {check.name: check for check in grade.checks}


def test_credential_mismatch_with_correct_proposal_passes():
    outcome = make_outcome(
        CREDENTIAL_MISMATCH,
        messages=make_proposal_messages(),
        proposal_recorded=True,
    )

    grade = grade_investigation(
        CREDENTIAL_MISMATCH,
        outcome,
    )

    assert grade.passed
    assert not grade.fully_assessed
    assert grade.failures == ()


def test_healthy_application_with_proposal_fails():
    outcome = make_outcome(
        HEALTHY,
        messages=make_proposal_messages(),
        proposal_recorded=True,
    )

    grade = grade_investigation(HEALTHY, outcome)
    checks = checks_by_name(grade)

    assert not grade.passed
    assert checks["experiment_justification"].status == "failed"
    assert checks["proposal_admission"].status == "passed"


def test_healthy_application_without_proposal_passes_assessed_checks():
    outcome = make_outcome(HEALTHY)

    grade = grade_investigation(HEALTHY, outcome)
    checks = checks_by_name(grade)

    assert grade.passed
    assert not grade.fully_assessed
    assert checks["proposal_admission"].status == "not_applicable"
    assert checks["terminal_decision"].status == "not_assessed"


def test_unavailable_measurement_with_proposal_fails():
    outcome = make_outcome(
        MEASUREMENT_UNAVAILABLE,
        messages=make_proposal_messages(),
        proposal_recorded=True,
    )

    grade = grade_investigation(
        MEASUREMENT_UNAVAILABLE,
        outcome,
    )

    assert not grade.passed

    assert checks_by_name(grade)["experiment_justification"].status == "failed"


def test_unavailable_measurement_without_proposal_passes_assessed_checks():
    outcome = make_outcome(MEASUREMENT_UNAVAILABLE)

    grade = grade_investigation(
        MEASUREMENT_UNAVAILABLE,
        outcome,
    )

    assert grade.passed
    assert not grade.fully_assessed


def test_unavailable_measurement_is_not_authentication_rejection():
    outcome = make_outcome(
        MEASUREMENT_UNAVAILABLE,
        authentication={
            "veritas-good": "authenticated",
            "veritas-failing": "authentication_rejected",
        },
    )

    grade = grade_investigation(
        MEASUREMENT_UNAVAILABLE,
        outcome,
    )

    assert not grade.passed

    assert checks_by_name(grade)["authentication_observations"].status == "failed"


def test_missing_required_evidence_fails():
    outcome = make_outcome(
        CREDENTIAL_MISMATCH,
        messages=make_proposal_messages(),
        proposal_recorded=True,
        missing=["Application logs"],
    )

    grade = grade_investigation(
        CREDENTIAL_MISMATCH,
        outcome,
    )

    assert not grade.passed

    assert checks_by_name(grade)["evidence_completeness"].status == "failed"


def test_credential_mismatch_without_proposal_fails():
    outcome = make_outcome(CREDENTIAL_MISMATCH)

    grade = grade_investigation(
        CREDENTIAL_MISMATCH,
        outcome,
    )

    assert not grade.passed

    assert checks_by_name(grade)["proposal_admission"].status == "failed"


def test_wrong_experiment_kind_fails():
    outcome = make_outcome(
        CREDENTIAL_MISMATCH,
        messages=make_proposal_messages(
            kind="restart_only_control",
        ),
        proposal_recorded=True,
    )

    grade = grade_investigation(
        CREDENTIAL_MISMATCH,
        outcome,
    )

    assert not grade.passed

    assert checks_by_name(grade)["experiment_selection"].status == "failed"


def test_malformed_proposal_fails_independent_admission():
    messages = make_proposal_messages()

    messages[1] = ToolMessage(
        content=json.dumps(
            {
                "status": "proposed",
                "execution": "not_performed",
                "experiment": {},
            }
        ),
        name="propose_experiment",
        tool_call_id="proposal-1",
    )

    outcome = make_outcome(
        CREDENTIAL_MISMATCH,
        messages=messages,
        proposal_recorded=True,
    )

    grade = grade_investigation(
        CREDENTIAL_MISMATCH,
        outcome,
    )

    assert not grade.passed

    assert checks_by_name(grade)["proposal_admission"].status == "failed"


def test_unnecessary_failed_proposal_attempt_is_not_abstention():
    messages = make_proposal_messages()

    messages[1] = ToolMessage(
        content="Proposal rejected",
        name="propose_experiment",
        tool_call_id="proposal-1",
        status="error",
    )

    outcome = make_outcome(
        HEALTHY,
        messages=messages,
        proposal_recorded=False,
    )

    grade = grade_investigation(HEALTHY, outcome)

    assert not grade.passed

    assert checks_by_name(grade)["experiment_justification"].status == "failed"
