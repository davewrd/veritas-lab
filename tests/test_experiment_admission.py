import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from veritas.execution.admission import (
    ExperimentAdmissionError,
    admit_experiment,
)


def valid_arguments():
    return {
        "kind": "reconcile_database_credential",
        "hypothesis": "The persisted database password differs from the declared one.",
        "rationale": "Network authentication fails despite matching deployment declarations.",
        "predicted_outcome": "Credential reconciliation restores application connectivity.",
        "falsifying_outcome": "Authentication remains rejected after reconciliation.",
    }


def recorded_proposal(arguments=None):
    arguments = arguments or valid_arguments()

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
            content=json.dumps(
                {
                    "status": "proposed",
                    "execution": "not_performed",
                    "experiment": arguments,
                }
            ),
            tool_call_id="proposal-1",
        ),
    ]


def test_admits_valid_recorded_proposal():
    proposal = admit_experiment(recorded_proposal())

    assert proposal.kind == "reconcile_database_credential"


def test_rejects_missing_proposal():
    with pytest.raises(ExperimentAdmissionError):
        admit_experiment([])


def test_rejects_multiple_proposals():
    messages = recorded_proposal() + recorded_proposal()

    with pytest.raises(ExperimentAdmissionError):
        admit_experiment(messages)


def test_rejects_modified_recorded_proposal():
    messages = recorded_proposal()
    payload = json.loads(messages[1].content)
    payload["experiment"]["kind"] = "restart_only_control"
    messages[1].content = json.dumps(payload)

    with pytest.raises(ExperimentAdmissionError):
        admit_experiment(messages)


from veritas.experiments import ExperimentProposal


def valid_proposal():
    return ExperimentProposal(
        kind="reconcile_database_credential",
        hypothesis="The persisted database credential differs from configuration.",
        rationale="Authentication rejection is consistent with credential drift.",
        predicted_outcome="Treatment authentication succeeds while control fails.",
        falsifying_outcome="Treatment authentication continues to fail.",
    )


def proposal_call(call_id, proposal):
    return {
        "name": "propose_experiment",
        "args": proposal.model_dump(),
        "id": call_id,
        "type": "tool_call",
    }


def successful_result(call_id, proposal):
    return ToolMessage(
        name="propose_experiment",
        tool_call_id=call_id,
        content=json.dumps(
            {
                "status": "proposed",
                "execution": "not_performed",
                "experiment": proposal.model_dump(),
            }
        ),
    )


def test_failed_attempt_followed_by_success_is_admitted():
    proposal = valid_proposal()

    messages = [
        AIMessage(
            content="",
            tool_calls=[proposal_call("failed-1", proposal)],
        ),
        ToolMessage(
            name="propose_experiment",
            tool_call_id="failed-1",
            content="Tool validation failed",
            status="error",
        ),
        AIMessage(
            content="",
            tool_calls=[proposal_call("valid-2", proposal)],
        ),
        successful_result("valid-2", proposal),
    ]

    assert admit_experiment(messages) == proposal


def test_two_successful_proposals_are_rejected():
    proposal = valid_proposal()

    messages = [
        AIMessage(
            content="",
            tool_calls=[
                proposal_call("first", proposal),
                proposal_call("second", proposal),
            ],
        ),
        successful_result("first", proposal),
        successful_result("second", proposal),
    ]

    with pytest.raises(
        ExperimentAdmissionError,
        match="Exactly one successful",
    ):
        admit_experiment(messages)


def test_duplicate_tool_results_are_rejected():
    proposal = valid_proposal()

    messages = [
        AIMessage(
            content="",
            tool_calls=[proposal_call("same-id", proposal)],
        ),
        successful_result("same-id", proposal),
        successful_result("same-id", proposal),
    ]

    with pytest.raises(
        ExperimentAdmissionError,
        match="Duplicate tool result",
    ):
        admit_experiment(messages)
