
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
