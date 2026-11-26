import json

import pytest
from pydantic import ValidationError

from veritas.experiments import ExperimentProposal, propose_experiment


def test_valid_experiment_proposal():
    result = json.loads(
        propose_experiment.invoke(
            {
                "kind": "reconcile_database_credential",
                "hypothesis": (
                    "The persisted PostgreSQL crcedential differs "
                    "from the declared application configuration."
                ),
                "rationale": (
                    "Miniflux reports a database password "
                    "authentication failure."
                ),
                "predicted_outcome": (
                    "Miniflux starts after the credential is "
                    "reconciled on a disposable copy."
                ),
                "falsifying_outcome": (
                    "Miniflux still fails authentication after "
                    "the credential reconciliation."
                ),
            }
        )
    )

    assert result["status"] == "proposed"
    assert result["execution"] == "not_performed"
    assert result["experiment"]["kind"] == (
        "reconcile_database_credential"
    )

def test_unsupported_experiment_rejected():
    with pytest.raises(ValidationError):
        ExperimentProposal(
            kind="delete_datatbase",
            hypothesis="The database contains invalid configuration",
            rationale="The application cannot authenticate to its database",
            predicted_outcome="The application starts successfully",
            falsifying_outcome="The application continues to fail"
        )

def test_short_hypothesis_rejected():
    with pytest.raises(ValidationError):
        ExperimentProposal(
            kind="restart_only_control",
            hypothesis="Wrong password",
            rationale="A restart could separate startup issues from state issues",
            predicted_outcome="The unchanged application remains unable to start",
            falsifying_outcome="The application starts without a configuration change"
        )