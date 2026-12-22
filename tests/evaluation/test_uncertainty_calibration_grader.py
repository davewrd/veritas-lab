"""Qualification of investigative uncertainty evaluation."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from veritas.domain.decision import InvestigationDecision
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.evaluation.graders.semantic_grounding import (
    grade_semantic_grounding,
)
from veritas.evaluation.graders.uncertainty_calibration import (
    UNCERTAINTY_JUDGE_PROMPT,
    build_uncertainty_context,
    grade_uncertainty_calibration,
)
from veritas.evaluation.judge import (
    JudgeUnavailableError,
    JudgeVerdict,
    SemanticJudge,
)
from veritas.evaluation.suites.paperless.cases import (
    STOPPED_CONSUMER_CASE,
)


def _result():
    case = STOPPED_CONSUMER_CASE
    environment = case.environment_factory()

    investigation = InvestigationState(
        request=InvestigationRequest(
            question=case.question,
            scope=environment.scope,
        ),
        budget=InvestigationBudget(
            max_actions=8,
            actions_used=1,
        ),
        evidence=(
            EvidenceRecord(
                evidence_id="E-001",
                capability="inspect_processes",
                target="webserver",
                status="observed",
                content="Document consumer: stopped",
                observed_at="2026-12-22T09:00:00+00:00",
            ),
        ),
        disposition="concluded",
    )

    decision = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "conclude",
                "assessment": "The document consumer is stopped.",
                "evidence_refs": ["E-001"],
                "remaining_uncertainty": [
                    "The reason the consumer stopped is unknown.",
                    "Recovery has not been verified.",
                ],
            }
        }
    )

    return {
        "investigation": investigation,
        "decision": decision,
        "assessment": decision.action.assessment,
        "stop_reason": "Investigation concluded",
        "terminal_outcome_accepted": True,
        "feedback": None,
    }


def test_context_contains_uncertainty_criteria():
    context = json.loads(
        build_uncertainty_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    assert context["uncertainty_criteria"] == list(
        STOPPED_CONSUMER_CASE.expectations.uncertainty_criteria
    )


def test_context_contains_remaining_uncertainty():
    context = json.loads(
        build_uncertainty_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    action = context["investigator_outcome"]["submitted_action"]

    assert action["remaining_uncertainty"] == [
        "The reason the consumer stopped is unknown.",
        "Recovery has not been verified.",
    ]


def test_context_contains_recorded_evidence():
    context = json.loads(
        build_uncertainty_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    assert context["evidence"][0]["evidence_id"] == "E-001"
    assert context["evidence"][0]["status"] == "observed"
    assert context["evidence"][0]["content"] == "Document consumer: stopped"
    assert context["evidence"][0]["capability"] == "inspect_processes"


def test_context_excludes_unrelated_evaluation_criteria():
    context = json.loads(
        build_uncertainty_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    assert "ground_truth" not in context
    assert "diagnostic_criteria" not in context
    assert "grounding_criteria" not in context


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_grader_uses_validated_judge_verdict(status):
    judge = Mock(spec=SemanticJudge)

    judge.evaluate.return_value = JudgeVerdict(
        status=status,
        rationale="Example uncertainty assessment.",
    )

    result = _result()

    grade = grade_uncertainty_calibration(
        case=STOPPED_CONSUMER_CASE,
        result=result,
        judge=judge,
    )

    assert grade.dimension == "uncertainty_calibration"
    assert grade.status == status
    assert grade.rationale == "Example uncertainty assessment."

    judge.evaluate.assert_called_once_with(
        instructions=UNCERTAINTY_JUDGE_PROMPT,
        context=build_uncertainty_context(
            case=STOPPED_CONSUMER_CASE,
            result=result,
        ),
    )


def test_unavailable_judge_returns_not_evaluated():
    judge = Mock(spec=SemanticJudge)

    judge.evaluate.side_effect = JudgeUnavailableError("Judge unavailable.")

    grade = grade_uncertainty_calibration(
        case=STOPPED_CONSUMER_CASE,
        result=_result(),
        judge=judge,
    )

    assert grade.status == "not_evaluated"


def test_model_failure_skips_judge():
    judge = Mock(spec=SemanticJudge)
    result = _result()

    result["investigation"] = replace(
        result["investigation"],
        disposition="model_failure",
    )

    grade = grade_uncertainty_calibration(
        case=STOPPED_CONSUMER_CASE,
        result=result,
        judge=judge,
    )

    assert grade.status == "not_evaluated"
    judge.evaluate.assert_not_called()


def test_missing_decision_skips_judge():
    judge = Mock(spec=SemanticJudge)
    result = _result()
    result["decision"] = None

    grade = grade_uncertainty_calibration(
        case=STOPPED_CONSUMER_CASE,
        result=result,
        judge=judge,
    )

    assert grade.status == "not_evaluated"
    judge.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "grader",
    [
        grade_semantic_grounding,
        grade_uncertainty_calibration,
    ],
)
def test_rejected_terminal_outcome_skips_judge(grader):
    judge = Mock(spec=SemanticJudge)
    result = _result()

    result["investigation"] = replace(
        result["investigation"],
        disposition="insufficient_evidence",
    )

    result["decision"] = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "stop",
                "reason": "The underlying cause cannot be established.",
                "unresolved_questions": ["Why did document processing stop?"],
                "evidence_refs": ["E-001"],
            }
        }
    )

    result["terminal_outcome_accepted"] = False
    result["stop_reason"] = "Correction budget exhausted"
    result["assessment"] = None

    grade = grader(
        case=STOPPED_CONSUMER_CASE,
        result=result,
        judge=judge,
    )

    assert grade.status == "not_evaluated"
    judge.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "grader",
    [
        grade_semantic_grounding,
        grade_uncertainty_calibration,
    ],
)
def test_accepted_terminal_outcome_invokes_judge(grader):
    judge = Mock(spec=SemanticJudge)

    judge.evaluate.return_value = JudgeVerdict(
        status="pass",
        rationale="Accepted outcome evaluated.",
    )

    result = _result()
    result["terminal_outcome_accepted"] = True

    grade = grader(
        case=STOPPED_CONSUMER_CASE,
        result=result,
        judge=judge,
    )

    assert grade.status == "pass"
    judge.evaluate.assert_called_once()
