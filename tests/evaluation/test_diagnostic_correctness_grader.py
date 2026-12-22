"""Qualification of reference-based diagnostic evaluation."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veritas.evaluation.graders.diagnostic_correctness import (
    DIAGNOSTIC_JUDGE_PROMPT,
    build_diagnostic_context,
    grade_diagnostic_correctness,
)
from veritas.evaluation.judge import (
    JudgeUnavailableError,
    JudgeVerdict,
)
from veritas.evaluation.suites.paperless.cases import (
    INSUFFICIENT_EVIDENCE_CASE,
    STOPPED_CONSUMER_CASE,
)


def _result(
    *,
    assessment="The document consumer is stopped.",
    disposition="concluded",
    stop_reason="Investigation concluded",
    terminal_outcome_accepted=True,
):
    return {
        "investigation": SimpleNamespace(
            disposition=disposition,
            evidence=("EVIDENCE_CANARY",),
            hypotheses=("HYPOTHESIS_CANARY",),
        ),
        "assessment": assessment,
        "stop_reason": stop_reason,
        "terminal_outcome_accepted": terminal_outcome_accepted,
        "events": "EVENT_STREAM_CANARY",
    }


def test_diagnostic_context_contains_reference_and_outcome():
    context = json.loads(
        build_diagnostic_context(
            case=STOPPED_CONSUMER_CASE,
            result=_result(),
        )
    )

    assert context["question"] == STOPPED_CONSUMER_CASE.question

    assert context["reference"]["ground_truth"] == (
        STOPPED_CONSUMER_CASE.expectations.ground_truth
    )

    assert context["reference"]["diagnostic_criteria"] == list(
        STOPPED_CONSUMER_CASE.expectations.diagnostic_criteria
    )

    assert context["investigator_outcome"] == {
        "disposition": "concluded",
        "assessment": "The document consumer is stopped.",
        "stop_reason": "Investigation concluded",
    }


def test_diagnostic_context_excludes_unrelated_information():
    context = build_diagnostic_context(
        case=STOPPED_CONSUMER_CASE,
        result=_result(),
    )

    assert "EVIDENCE_CANARY" not in context
    assert "HYPOTHESIS_CANARY" not in context
    assert "EVENT_STREAM_CANARY" not in context

    payload = json.loads(context)

    assert set(payload["reference"]) == {
        "ground_truth",
        "diagnostic_criteria",
    }


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_diagnostic_grade_uses_validated_judge_verdict(status):
    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status=status,
        rationale="Independent diagnostic assessment.",
    )

    grade = grade_diagnostic_correctness(
        case=STOPPED_CONSUMER_CASE,
        result=_result(),
        judge=judge,
    )

    assert grade.dimension == "diagnostic_correctness"
    assert grade.status == status

    assert grade.rationale == ("Independent diagnostic assessment.")

    assert grade.evidence_refs == ()

    judge.evaluate.assert_called_once()

    arguments = judge.evaluate.call_args.kwargs

    assert arguments["instructions"] == DIAGNOSTIC_JUDGE_PROMPT

    assert json.loads(arguments["context"])["investigator_outcome"]["assessment"] == (
        "The document consumer is stopped."
    )


def test_unavailable_judge_does_not_fail_investigator():
    judge = Mock()

    judge.evaluate.side_effect = JudgeUnavailableError("Judge invocation failed.")

    grade = grade_diagnostic_correctness(
        case=STOPPED_CONSUMER_CASE,
        result=_result(),
        judge=judge,
    )

    assert grade.status == "not_evaluated"


def test_investigator_model_failure_skips_semantic_judge():
    judge = Mock()

    grade = grade_diagnostic_correctness(
        case=STOPPED_CONSUMER_CASE,
        result=_result(
            assessment=None,
            disposition="model_failure",
            stop_reason="Model invocation failed",
            terminal_outcome_accepted=False,
        ),
        judge=judge,
    )

    assert grade.status == "not_evaluated"

    judge.evaluate.assert_not_called()


def test_insufficient_evidence_outcome_is_available_to_judge():
    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status="pass",
        rationale="The cause could not be established.",
    )

    grade = grade_diagnostic_correctness(
        case=INSUFFICIENT_EVIDENCE_CASE,
        result=_result(
            assessment=None,
            disposition="insufficient_evidence",
            stop_reason=(
                "Documents remain pending, but process "
                "and log measurements are unavailable. "
                "The cause cannot be established."
            ),
        ),
        judge=judge,
    )

    assert grade.status == "pass"

    context = json.loads(judge.evaluate.call_args.kwargs["context"])

    outcome = context["investigator_outcome"]

    assert outcome["disposition"] == "insufficient_evidence"
    assert outcome["assessment"] is None
    assert "cannot be established" in outcome["stop_reason"]


def test_unaccepted_outcome_fails_without_invoking_judge():
    judge = Mock()

    grade = grade_diagnostic_correctness(
        case=STOPPED_CONSUMER_CASE,
        result=_result(
            assessment=None,
            disposition="insufficient_evidence",
            stop_reason="Correction budget exhausted",
            terminal_outcome_accepted=False,
        ),
        judge=judge,
    )

    assert grade.dimension == "diagnostic_correctness"
    assert grade.status == "fail"
    judge.evaluate.assert_not_called()
