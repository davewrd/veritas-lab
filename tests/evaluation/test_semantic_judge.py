"""Qualification of structured semantic judge invocation."""

from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from veritas.evaluation.judge import (
    JudgeUnavailableError,
    JudgeVerdict,
    SemanticJudge,
)


@pytest.mark.parametrize("status", ["pass", "fail"])
def test_judge_returns_structured_verdict(status):
    model = Mock()

    verdict = JudgeVerdict(
        status=status,
        rationale="Example semantic assessment.",
    )

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.return_value = verdict

    judge = SemanticJudge(model)

    result = judge.evaluate(
        instructions="Evaluate diagnostic correctness.",
        context='{"assessment": "Example diagnosis"}',
    )

    assert result == verdict

    model.with_structured_output.assert_called_once_with(
        JudgeVerdict,
        method="function_calling",
    )

    messages = structured_model.invoke.call_args.args[0]

    assert len(messages) == 2

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    assert messages[0].content == ("Evaluate diagnostic correctness.")

    assert messages[1].content == ('{"assessment": "Example diagnosis"}')


def test_judge_rejects_invalid_status():
    with pytest.raises(ValidationError):
        JudgeVerdict(
            status="not_evaluated",
            rationale="Example rationale.",
        )


def test_judge_rejects_blank_rationale():
    with pytest.raises(ValidationError):
        JudgeVerdict(
            status="pass",
            rationale="   ",
        )


def test_judge_rejects_additional_fields():
    with pytest.raises(ValidationError):
        JudgeVerdict(
            status="pass",
            rationale="Example rationale.",
            unexpected="Unexpected output",
        )


def test_judge_rejects_unstructured_response():
    model = Mock()

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.return_value = {
        "status": "pass",
        "rationale": "Unvalidated response.",
    }

    judge = SemanticJudge(model)

    with pytest.raises(JudgeUnavailableError):
        judge.evaluate(
            instructions="Evaluate.",
            context="Example outcome.",
        )


def test_judge_handles_model_invocation_failure():
    model = Mock()

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.side_effect = RuntimeError("SENSITIVE_ERROR_CANARY")

    judge = SemanticJudge(model)

    with pytest.raises(JudgeUnavailableError) as error:
        judge.evaluate(
            instructions="Evaluate.",
            context="Example outcome.",
        )

    assert "RuntimeError" in str(error.value)
    assert "SENSITIVE_ERROR_CANARY" not in str(error.value)


def test_judge_handles_structured_model_setup_failure():
    model = Mock()

    model.with_structured_output.side_effect = RuntimeError(
        "Unable to configure structured output."
    )

    judge = SemanticJudge(model)

    with pytest.raises(JudgeUnavailableError):
        judge.evaluate(
            instructions="Evaluate.",
            context="Example outcome.",
        )
