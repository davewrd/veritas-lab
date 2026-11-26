import json
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field


class ExperimentProposal(BaseModel):
    kind: Literal[
        "restart_only_control",
        "reconcile_database_credential",
    ]

    hypothesis: str = Field(min_length=15)
    rationale: str = Field(min_length=15)
    predicted_outcome: str = Field(min_length=15)
    falsifying_outcome: str = Field(min_length=15)

@tool(args_schema=ExperimentProposal)
def propose_experiment(
    kind: Literal[
        "restart_only_control",
        "reconcile_database_credential",
    ],
    hypothesis: str,
    rationale: str,
    predicted_outcome: str,
    falsifying_outcome: str,
) -> str:
    """Propose one controlled experiment for the Miniflux failure.
    
    Allowed experiment kinds:
    - retstart_only_control: Restart an unchanged disposable clone.
    - reconcile_database_credential: Align the PostgreSQL role credential
      with the application's declared credential on a disposable clone.

    This tool records a proposal only. It does not execute anything.
    Do not supply credentials, shell commands or SQL.
    """
    proposal = ExperimentProposal(
        kind=kind,
        hypothesis=hypothesis,
        rationale=rationale,
        predicted_outcome=predicted_outcome,
        falsifying_outcome=falsifying_outcome,
    )

    return json.dumps(
        {
            "status": "proposed",
            "execution": "not_performed",
            "experiment": proposal.model_dump(),
        }
    )