"""AI Engineering: Agent harness composition testing.

Verifies that application assembly connects the real
investigation components without initiating model inference
or operational capability execution.
"""

import json
from unittest.mock import Mock

from pydantic import BaseModel, ConfigDict

from veritas.application.investigation_graph import InvestigationGraph
from veritas.bootstrap import build_investigation_graph
from veritas.domain.capability import CapabilityDescriptor, CapabilityResult
from veritas.domain.decision import InvestigationDecision
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)


class EmptyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


def test_build_investigation_graph_does_not_execute():
    model = Mock()

    handler = Mock(
        return_value=CapabilityResult(
            status="observed",
            content="Example observation",
        )
    )

    registry = CapabilityRegistry(
        (
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="inspect_service",
                    description="Inspect a service.",
                    target_kind="resource",
                    parameters=EmptyParameters,
                ),
                handler=handler,
            ),
        )
    )

    graph = build_investigation_graph(
        model=model,
        registry=registry,
    )

    assert isinstance(graph, InvestigationGraph)

    model.with_structured_output.assert_called_once_with(
        InvestigationDecision,
        method="function_calling",
    )

    model.invoke.assert_not_called()

    model.with_structured_output.return_value.invoke.assert_not_called()

    handler.assert_not_called()


def test_assembled_graph_executes_investigation():
    model = Mock()

    handler = Mock(
        return_value=CapabilityResult(
            status="observed",
            content="Document consumer is stopped",
        )
    )

    registry = CapabilityRegistry(
        (
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="inspect_processes",
                    description="Inspect service processes.",
                    target_kind="resource",
                    parameters=EmptyParameters,
                ),
                handler=handler,
            ),
        )
    )

    state = InvestigationState(
        request=InvestigationRequest(
            question="Why are documents not being processed?",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("inspect_processes",),
                allowed_resources=("webserver",),
            ),
        ),
        budget=InvestigationBudget(max_actions=3),
    )

    # AI Engineering: Context-aware model test double.
    #
    # Produces deterministic decisions using the actual
    # context supplied by the investigation harness.

    def respond(messages):
        context = json.loads(messages[1].content)

        if not context["evidence"]:
            return InvestigationDecision.model_validate(
                {
                    "action": {
                        "kind": "observe",
                        "capability": "inspect_processes",
                        "target": "webserver",
                        "question_to_resolve": ("Is the document consumer running?"),
                        "evidence_refs": [],
                        "parameters": {},
                    }
                }
            )

        evidence = context["evidence"][0]

        return InvestigationDecision.model_validate(
            {
                "action": {
                    "kind": "conclude",
                    "assessment": "The document consumer is stopped.",
                    "evidence_refs": [evidence["evidence_id"]],
                    "remaining_uncertainty": [
                        "The reason the consumer stopped is unknown."
                    ],
                }
            }
        )

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.side_effect = respond

    graph = build_investigation_graph(
        model=model,
        registry=registry,
    )

    result = graph.investigate(
        investigation=state,
        max_decisions=4,
        max_repairs=1,
    )

    final_state = result["investigation"]

    assert final_state.terminal
    assert final_state.disposition == "concluded"
    assert result["decisions_used"] == 2
    assert result["repairs_used"] == 0

    assert result["assessment"] == "The document consumer is stopped."

    assert structured_model.invoke.call_count == 2
    handler.assert_called_once()

    assert final_state.budget.actions_used == 1
    assert final_state.budget.remaining == 2
    assert len(final_state.evidence) == 1

    evidence = final_state.evidence[0]

    assert evidence.capability == "inspect_processes"
    assert evidence.target == "webserver"
    assert evidence.status == "observed"
    assert evidence.content == "Document consumer is stopped"

    assert result["decision"].action.evidence_refs == [evidence.evidence_id]

    assert state.evidence == ()
    assert state.hypotheses == ()
    assert state.budget.actions_used == 0
    assert final_state.request.scope == state.request.scope

    second_invocation = structured_model.invoke.call_args_list[1]
    second_messages = second_invocation.args[0]
    second_context = json.loads(second_messages[1].content)

    assert second_context["evidence"][0]["evidence_id"] == (evidence.evidence_id)
