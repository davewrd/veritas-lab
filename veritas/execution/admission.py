import json

from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from veritas.experiments import ExperimentProposal


class ExperimentAdmissionError(Exception):
    """An agent proposal cannot be admitted for execution."""

def admit_experiment(messages: list) -> ExperimentProposal:
    """Extract exactly one successfully recorded experiment proposal."""

    proposals = {}
    results = {}
    proposal_count = 0

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == "propose_experiment":
                    proposal_count += 1
                    proposals[call["id"]] = call

        elif isinstance(message, ToolMessage):
            results[message.tool_call_id] = message

    if proposal_count != 1:
        raise ExperimentAdmissionError(
            "Exactly one experiment proposal is required"
        )

    call_id, call = next(iter(proposals.items()))
    result = results.get(call_id)

    if result is None or result.status == "error":
        raise ExperimentAdmissionError(
            "Experiment proposal was not successfully recorded"
        )

    try:
        payload = json.loads(result.content)

        if (
            payload.get("status") != "proposed"
            or payload.get("execution") != "not_performed"
        ):
            raise ExperimentAdmissionError(
                "Unexpected experiment proposal status"
            )

        proposal = ExperimentProposal.model_validate(
            payload["experiment"]
        )

        submitted = ExperimentProposal.model_validate(
            call["args"]
        )

        if proposal != submitted:
            raise ExperimentAdmissionError(
                "Recorded proposal differs from submitted proposal"
            )

    except (TypeError, ValueError, KeyError, ValidationError) as exc:
        raise ExperimentAdmissionError(
            "Invalid experiment proposal"
        ) from exc

    return proposal
            
