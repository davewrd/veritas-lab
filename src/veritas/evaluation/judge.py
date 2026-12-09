"""Independent semantic evaluation.

Uses a separate structured LLM invocation to evaluate
completed agent behaviour against explicit grading criteria.

The judge has no operational capabilities and cannot influence
the investigation that it is evaluating.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, field_validator


class JudgeVerdict(BaseModel):
    """Structured semantic assessment returned by an evaluation model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["pass", "fail"]
    rationale: str

    @field_validator("rationale")
    @classmethod
    def validate_rationale(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Judge rationale is required")

        return value


class JudgeUnavailableError(RuntimeError):
    """The semantic evaluation could not be completed"""


class SemanticJudge:
    """Invoke a model using an isolated evaluation context."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def evaluate(
        self,
        *,
        instructions: str,
        context: str,
    ) -> JudgeVerdict:
        """Request and validate one independent semantic judgement."""

        messages = [
            SystemMessage(content=instructions),
            HumanMessage(content=context),
        ]

        try:
            structured_model = self._model.with_structured_output(
                JudgeVerdict,
                method="function_calling",
            )

            response = structured_model.invoke(messages)

        except Exception as error:  # noqa: BLE001
            raise JudgeUnavailableError(
                f"Judge invocation failed: {type(error).__name__}"
            ) from None

        if not isinstance(response, JudgeVerdict):
            raise JudgeUnavailableError(
                "Judge returned an invalid structured response."
            )

        return response
