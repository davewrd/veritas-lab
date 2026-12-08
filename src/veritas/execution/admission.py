import json

from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from veritas.experiments import ExperimentProposal


class ExperimentAdmissionError(Exception):
    """An agent proposal cannot be admitted for execution."""


def admit_experiment(messages: list) -> ExperimentProposal:
    """Admit exactly one successfully recorded experiment proposal."""

    calls = []
    results = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == "propose_experiment":
                    calls.append(call)

        elif isinstance(message, ToolMessage):
            if message.tool_call_id in results:
                raise ExperimentAdmissionError("Duplicate tool result ID")

            results[message.tool_call_id] = message

    admitted = []

    for call in calls:
        result = results.get(call["id"])

        if result is None:
            raise ExperimentAdmissionError("Experiment proposal result missing")

        if result.name is not None and result.name != "propose_experiment":
            raise ExperimentAdmissionError("Experiment proposal tool result mismatch")

        if result.status == "error":
            # A failed tool invocation is not an admitted proposal.
            continue

        try:
            payload = json.loads(result.content)

            if not isinstance(payload, dict):
                raise TypeError("Invalid proposal envelope")

            if (
                payload.get("status") != "proposed"
                or payload.get("execution") != "not_performed"
            ):
                raise ValueError("Unexpected proposal status")

            recorded = ExperimentProposal.model_validate(payload["experiment"])

            submitted = ExperimentProposal.model_validate(call["args"])

            if recorded != submitted:
                raise ValueError("Proposal mismatch")

        except (TypeError, ValueError, KeyError, ValidationError) as exc:
            raise ExperimentAdmissionError(
                "Invalid successful experiment proposal"
            ) from exc

        admitted.append(recorded)

    if len(admitted) != 1:
        raise ExperimentAdmissionError(
            "Exactly one successful experiment proposal is required"
        )

    return admitted[0]
