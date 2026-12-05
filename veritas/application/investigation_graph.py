"""
AI Engineering: Agent orchestration and bounded autonomy.

Uses langGraph to coordinate model decisions, deterministic
admission, capability execution and investigation state transitions.

The LLM selects investigative actions, while the graph controls
execution flow, termination and independent decision limits.
"""

import logging
from dataclasses import replace
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from veritas.application.decision_engine import DecisionEngine
from veritas.domain.decision import (
    ConcludeAction,
    InvestigationDecision,
    ObserveAction,
    RequestCapabilityAction,
    StopAction,
)
from veritas.domain.investigation import InvestigationState
from veritas.runtime.admission import AdmissionError
from veritas.runtime.executor import CapabilityExecutor
from veritas.runtime.hypotheses import (
    HypothesisRevision,
    HypothesisRevisionError,
)

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    investigation: InvestigationState
    decision: InvestigationDecision | None
    decisions_used: int
    max_decisions: int
    assessment: str | None
    stop_reason: str | None


class InvestigationGraph:
    def __init__(
        self,
        engine: DecisionEngine,
        executor: CapabilityExecutor,
    ) -> None:
        self._engine = engine
        self._executor = executor
        self._hypothesis_revision = HypothesisRevision()

        builder = StateGraph(GraphState)

        builder.add_node("decide", self._decide)
        builder.add_node("observe", self._observe)
        builder.add_node("finalise", self._finalise)

        builder.add_edge(START, "decide")

        builder.add_conditional_edges(
            "decide",
            self._route_decision,
            {
                "observe": "observe",
                "finalise": "finalise",
                "end": END,
            },
        )

        builder.add_conditional_edges(
            "observe",
            self._route_observation,
            {
                "decide": "decide",
                "end": END,
            },
        )

        builder.add_edge("finalise", END)

        self._graph = builder.compile()

    # AI engineering: Hypothesis-aware model invocation.
    # Obtains proposed hypotheses and an investigative action
    # in one model call. Hypotheses must be independently
    # validated before becoming authoritative working state.
    def _decide(self, state: GraphState) -> dict:
        investigation = state["investigation"]

        if investigation.terminal:
            return {"decision": None}

        if state["decisions_used"] >= state["max_decisions"]:
            logger.info("Decision budget exhausted")

            return {
                "investigation": replace(
                    investigation,
                    disposition="budget_exhausted",
                ),
                "decision": None,
                "stop_reason": "Decision budget exhausted",
            }

        decisions_used = state["decisions_used"] + 1

        logger.info(
            "Investigation decisions: %d/%d",
            decisions_used,
            state["max_decisions"],
        )

        decision = self._engine.decide(investigation)

        try:
            updated = self._hypothesis_revision.apply(
                investigation,
                decision.hypotheses,
            )
        except HypothesisRevisionError:
            logger.warning("Investigation stopped: invalid hypothesis revision")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "decision": decision,
                "decisions_used": decisions_used,
                "stop_reason": "Invalid hypothesis revision",
            }

        return {
            "investigation": updated,
            "decision": decision,
            "decisions_used": decisions_used,
        }

    # AI Engineering: Deterministic action routing.
    # The model proposes an action, but cannot control which
    # graph nodes exist or bypass the execution boundary.
    def _route_decision(
        self,
        state: GraphState,
    ) -> Literal["observe", "finalise", "end"]:
        if state["investigation"].terminal:
            return "end"

        decision = state["decision"]

        if decision is None:
            return "end"

        if isinstance(decision.action, ObserveAction):
            return "observe"

        return "finalise"

    # AI Engineering: Controlled tool execution.
    # Delegates operational requests to the trusted executor.
    # A rejected request terminates the investigation rather
    # than granting access or silently bypassing admission.
    def _observe(self, state: GraphState) -> dict:
        investigation = state["investigation"]
        decision = state["decision"]

        if decision is None or not isinstance(
            decision.action,
            ObserveAction,
        ):
            raise ValueError("Expected observation decision")

        if investigation.budget.exhausted:
            return {
                "investigation": replace(
                    investigation,
                    disposition="budget_exhausted",
                ),
                "stop_reason": "Observation budget exhausted",
            }

        try:
            updated = self._executor.execute_observation(
                investigation,
                decision.action,
            )
        except AdmissionError:
            logger.warning("Investigation stopped: admission rejected")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "stop_reason": "Observation rejected by admission",
            }

        return {"investigation": updated}

    def _route_observation(
        self,
        state: GraphState,
    ) -> Literal["decide", "end"]:
        if state["investigation"].terminal:
            return "end"

        return "decide"

    # AI Engineering: Evidence-referenced termination.
    # Checks that a conclusion references actual successful
    # observations. This validates reference integrity,
    # not whether the model's reasoning is factually correct.
    def _finalise(self, state: GraphState) -> dict:
        investigation = state["investigation"]
        decision = state["decision"]

        if decision is None:
            raise ValueError("Expected terminal decision")

        action = decision.action

        if isinstance(action, ConcludeAction):
            observed_evidence = {
                record.evidence_id
                for record in investigation.evidence
                if record.status == "observed"
            }

            if not action.evidence_refs or not set(action.evidence_refs).issubset(
                observed_evidence
            ):
                logger.warning("Conclusion rejected: invalid evidence references")

                return {
                    "investigation": replace(
                        investigation,
                        disposition="insufficient_evidence",
                    ),
                    "stop_reason": "Conclusion references invalid evidence",
                }

            logger.info("Investigation concluded")

            return {
                "investigation": replace(
                    investigation,
                    disposition="concluded",
                ),
                "assessment": action.assessment,
                "stop_reason": "Investigation concluded",
            }

        if isinstance(action, StopAction):
            logger.info("Model requested investigation stop")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "stop_reason": action.reason,
            }

        if isinstance(action, RequestCapabilityAction):
            logger.info("Additional capability requested")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "stop_reason": "Additional capability requires authorisation",
            }

        raise ValueError("Unsupported terminal action")

    # AI Engineering: Autonomous investigation entry point.

    # Initialise orchestration state and enforce an explicit
    # graph recursion limit as an additional safety backup.
    def investigate(
        self,
        investigation: InvestigationState,
        max_decisions: int = 10,
    ) -> GraphState:
        if max_decisions < 1:
            raise ValueError("Decision budget must be positive")

        initial_state: GraphState = {
            "investigation": investigation,
            "decision": None,
            "decisions_used": 0,
            "max_decisions": max_decisions,
            "assessment": None,
            "stop_reason": None,
        }

        logger.info("Starting autonomous investigation")

        result = self._graph.invoke(
            initial_state,
            config={
                "recursion_limit": max_decisions * 3 + 5,
            },
        )

        logger.info(
            "Investigation finished: disposition=%s",
            result["investigation"].disposition,
        )

        return result
