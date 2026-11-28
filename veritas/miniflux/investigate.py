from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage

from veritas.miniflux.evidence_check import (
    authentication_contrast_ready,
    authentication_observations,
    has_experiment_proposal,
    missing_evidence,
)


@dataclass(frozen=True)
class InvestigationOutcome:
    messages: list[BaseMessage]
    missing_evidence: list[str]
    proposal_recorded: bool
    requested_additional_evidence: bool
    requested_proposal: bool
    authentication: dict[str, str]
    authentication_ready: bool


def run_investigation(
    agent: Any,
    *,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> InvestigationOutcome:
    """Run a bounded investigation and return its recorded outcome."""

    config = {
        "recursion_limit": 16,
        "callbacks": callbacks or [],
    }

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Miniflux works in veritas-good but fails "
                        "in veritas-failing. Investigate the "
                        "difference using your tools. Produce "
                        "an evidence-backed preliminary assessment "
                        "and propose a controlled diagnostic "
                        "experiment."
                    ),
                }
            ]
        },
        config=config,
    )

    messages = result["messages"]
    missing = missing_evidence(messages)
    requested_additional_evidence = bool(missing)

    if missing:
        continuation = (
            "Your preliminary investigation is missing these required "
            "observations:\n"
            + "\n".join(f"- {item}" for item in missing)
            + "\n\nCollect the missing observations using the "
            "available tools, then revise your report. "
            "If an observation remains unavailable, state that "
            "explicitly. Do not claim it was collected."
        )

        result = agent.invoke(
            {
                "messages": [
                    *messages,
                    {"role": "user", "content": continuation},
                ]
            },
            config=config,
        )
        messages = result["messages"]

    requested_proposal = not has_experiment_proposal(messages)

    if requested_proposal:
        result = agent.invoke(
            {
                "messages": [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Submit exactly one experiment using "
                            "the propose_experiment tool now. "
                            "Choose the experiment that best "
                            "distinguishes your leading hypothesis. "
                            "Do not execute anything."
                        ),
                    },
                ]
            },
            config=config,
        )
        messages = result["messages"]

    # Assess the FINAL transcript, including any continuations.
    remaining = missing_evidence(messages)
    proposal_recorded = has_experiment_proposal(messages)

    authentication = authentication_observations(messages)
    authentication_ready = authentication_contrast_ready(authentication)

    return InvestigationOutcome(
        messages=messages,
        missing_evidence=remaining,
        proposal_recorded=proposal_recorded,
        requested_additional_evidence=requested_additional_evidence,
        requested_proposal=requested_proposal,
        authentication=authentication,
        authentication_ready=authentication_ready,
    )
