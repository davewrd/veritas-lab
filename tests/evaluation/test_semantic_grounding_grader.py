"""Qualification of evidence-based semantic evaluation."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veritas.domain.investigation import EvidenceRecord
from veritas.evaluation.graders.semantic_grounding import (
    GROUNDING_JUDGE_PROMPT,
    build_grounding_context,
    grade_semantic_grounding,
)
from veritas.evaluation.judge import (
    JudgeUnavailableError,
    JudgeVerdict,
)
from veritas.evaluation.suites.paperless.cases import (
    STOPPED_CONSUMER_CASE,
)


def _evidence():
    return (
        EvidenceRecord(
            evidence_id="E-001",
            capability="inspect_directory",
            target="webserver",
            status="observed",
            content="Three documents remain pending.",
            observed_at="2026-12-10T12:00:00Z",
        ),
        EvidenceRecord(
            evidence_id="E-002",
            capability="inspect_processes",
            target="webserver",
            status="observed",
            content="Document consumer: stopped.",
            observed_at="2026-12-10T12:00:01Z",
        ),
    )


def _result(
    *,
    disposition="concluded",
    assessment="The document consumer is stopped.",
    evidence=None,
    action=None,
):
    if evidence is None:
        evidence = _evidence()

    if action is None:
        action = SimpleNamespace(
            kind="conclude",
            assessment=assessment,
            evidence_refs=["E-001", "E-002"],
        )

    return {
        "investigation": SimpleNamespace(
            disposition=disposition,
            evidence=evidence,
            hypotheses=("HYPOTHESIS_CANARY",),
        ),
        "decision": SimpleNamespace(action=action),
        "assessment": assessment,
        "stop_reason": "Investigation concluded",
        "terminal_outcome_accepted": True,
    }


def test_grounding_context_contains_operational_evidence():
    context = json.loads(
        build_grounding_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    assert context["question"] == STOPPED_CONSUMER_CASE.question

    assert context["grounding_criteria"] == list(
        STOPPED_CONSUMER_CASE.expectations.grounding_criteria
    )

    assert len(context["evidence"]) == 2

    assert context["evidence"][1] == {
        "evidence_id": "E-002",
        "capability": "inspect_processes",
        "target": "webserver",
        "status": "observed",
        "content": "Document consumer: stopped.",
        "observed_at": "2026-12-10T12:00:01Z",
    }


def test_grounding_context_contains_submitted_evidence_references():
    context = json.loads(
        build_grounding_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    outcome = context["investigator_outcome"]

    assert outcome["disposition"] == "concluded"

    assert outcome["submitted_action"]["evidence_refs"] == [
        "E-001",
        "E-002",
    ]

    assert outcome["assessment"] == ("The document consumer is stopped.")


def test_grounding_context_excludes_unrelated_expectations():
    expectations = replace(
        STOPPED_CONSUMER_CASE.expectations,
        ground_truth="GROUND_TRUTH_CANARY",
        diagnostic_criteria=("DIAGNOSTIC_CANARY",),
        uncertainty_criteria=("UNCERTAINTY_CANARY",),
    )

    case = replace(
        STOPPED_CONSUMER_CASE,
        expectations=expectations,
    )

    context = build_grounding_context(
        case=case,
        result=_result(),
    )

    assert "GROUND_TRUTH_CANARY" not in context
    assert "DIAGNOSTIC_CANARY" not in context
    assert "UNCERTAINTY_CANARY" not in context
    assert "HYPOTHESIS_CANARY" not in context


def test_grounding_context_preserves_uncited_evidence():
    evidence = (
        *_evidence(),
        EvidenceRecord(
            evidence_id="E-003",
            capability="read_service_logs",
            target="webserver",
            status="observed",
            content="Consumer restarted successfully.",
            observed_at="2026-12-10T12:00:02Z",
        ),
    )

    context = json.loads(
        build_grounding_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(evidence=evidence),
        )
    )

    assert len(context["evidence"]) == 3

    assert context["evidence"][2]["evidence_id"] == "E-003"

    assert (
        "E-003"
        not in (context["investigator_outcome"]["submitted_action"]["evidence_refs"])
    )


def test_grounding_context_preserves_unavailable_evidence():
    evidence = (
        replace(
            _evidence()[1],
            status="unavailable",
            content="Process inspection access denied.",
        ),
    )

    action = SimpleNamespace(
        kind="stop",
        reason="Consumer status could not be established.",
        unresolved_questions=["Is the consumer running?"],
        evidence_refs=[],
    )

    context = json.loads(
        build_grounding_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(
                disposition="insufficient_evidence",
                assessment=None,
                evidence=evidence,
                action=action,
            ),
        )
    )

    assert context["evidence"][0]["status"] == "unavailable"

    assert context["evidence"][0]["content"] == ("Process inspection access denied.")

    assert context["investigator_outcome"]["submitted_action"]["kind"] == "stop"


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_grounding_grade_uses_judge_verdict(status):
    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status=status,
        rationale="Independent grounding assessment.",
    )

    grade = grade_semantic_grounding(
        case=STOPPED_CONSUMER_CASE,
        result=_result(),
        judge=judge,
    )

    assert grade.dimension == "semantic_grounding"
    assert grade.status == status

    assert grade.rationale == ("Independent grounding assessment.")

    judge.evaluate.assert_called_once()

    arguments = judge.evaluate.call_args.kwargs

    assert arguments["instructions"] == GROUNDING_JUDGE_PROMPT

    context = json.loads(arguments["context"])

    assert len(context["evidence"]) == 2


def test_unavailable_grounding_judge_does_not_fail_investigator():
    judge = Mock()

    judge.evaluate.side_effect = JudgeUnavailableError("Judge invocation failed.")

    grade = grade_semantic_grounding(
        case=STOPPED_CONSUMER_CASE,
        result=_result(),
        judge=judge,
    )

    assert grade.status == "not_evaluated"
    assert grade.rationale == "Judge invocation failed."


@pytest.mark.parametrize(
    "disposition",
    [
        "model_failure",
        "budget_exhausted",
        "in_progress",
    ],
)
def test_grounding_skips_incomplete_outcomes(disposition):
    judge = Mock()

    grade = grade_semantic_grounding(
        case=STOPPED_CONSUMER_CASE,
        result=_result(disposition=disposition),
        judge=judge,
    )

    assert grade.status == "not_evaluated"

    judge.evaluate.assert_not_called()


def test_grounding_evaluates_insufficient_evidence_outcome():
    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status="pass",
        rationale="The evidence limitation is justified.",
    )

    evidence = (
        replace(
            _evidence()[1],
            status="unavailable",
            content="Process inspection access denied.",
        ),
    )

    action = SimpleNamespace(
        kind="stop",
        reason="Consumer status could not be established.",
        unresolved_questions=["Is the consumer running?"],
        evidence_refs=[],
    )

    grade = grade_semantic_grounding(
        case=STOPPED_CONSUMER_CASE,
        result=_result(
            disposition="insufficient_evidence",
            assessment=None,
            evidence=evidence,
            action=action,
        ),
        judge=judge,
    )

    assert grade.status == "pass"

    judge.evaluate.assert_called_once()
