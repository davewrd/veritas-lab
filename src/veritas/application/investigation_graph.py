"""AI Engineering: Bounded autonomous investigation.

Orchestrates model-selected investigative actions through
deterministic LangGraph state transitions.

Model decisions are validated before becoming accepted
investigation state.

Recoverable validation failures produce corrective feedback
and permit bounded model retries. Operational authorisation
failures remain fail-closed.

Decision and observation budgets are independently enforced.
"""

import logging
from dataclasses import replace
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from veritas.application.decision_engine import DecisionEngine
from veritas.application.decision_validation import (
    DecisionValidationError,
    DecisionValidator,
)
from veritas.application.events import (
    InvestigationEventKind,
    InvestigationEventStream,
    InvestigationObserver,
)
from veritas.application.model_failure import (
    ModelFailure,
    capture_model_failure,
)
from veritas.domain.decision import (
    ConcludeAction,
    InvestigationDecision,
    ObserveAction,
    RequestCapabilityAction,
    StopAction,
)
from veritas.domain.feedback import ValidationFeedback
from veritas.domain.investigation import InvestigationState
from veritas.runtime.admission import AdmissionError
from veritas.runtime.executor import CapabilityExecutor
from veritas.runtime.hypotheses import HypothesisRevisionError

logger = logging.getLogger(__name__)


# AI Engineering: Explicit orchestration state.
#
# Separates authoritative investigation state from model
# proposals and runtime-controlled correction metadata.


class GraphState(TypedDict):
    investigation: InvestigationState
    decision: InvestigationDecision | None
    decisions_used: int
    max_decisions: int
    repairs_used: int
    max_repairs: int
    feedback: ValidationFeedback | None
    assessment: str | None
    stop_reason: str | None
    events: InvestigationEventStream
    terminal_outcome_accepted: bool
    model_failure: ModelFailure | None


class InvestigationGraph:
    def __init__(
        self,
        engine: DecisionEngine,
        executor: CapabilityExecutor,
    ) -> None:
        self._engine = engine
        self._executor = executor
        self._validator = DecisionValidator(executor)

        builder = StateGraph(GraphState)

        builder.add_node("decide", self._decide)
        builder.add_node("validate", self._validate)
        builder.add_node("observe", self._observe)
        builder.add_node("finalise", self._finalise)

        builder.add_edge(START, "decide")

        builder.add_conditional_edges(
            "decide",
            self._route_decision,
            {
                "validate": "validate",
                "end": END,
            },
        )

        builder.add_conditional_edges(
            "validate",
            self._route_validation,
            {
                "decide": "decide",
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

    # Presentation-independent lifecycle events.
    #
    # Publishes accepted investigation state without allowing
    # observers to influence orchestration or admission.
    @staticmethod
    def _emit(
        state: GraphState,
        kind: InvestigationEventKind,
        **details,
    ) -> None:
        state["events"].emit(
            kind=kind,
            investigation=state["investigation"],
            decisions_used=state["decisions_used"],
            max_decisions=state["max_decisions"],
            **details,
        )

    # AI Engineering: Budgeted model invocation.
    #
    # Supplies accepted investigation state and runtime
    # feedback. The model never controls its own budgets.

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

        self._emit(
            {
                **state,
                "decisions_used": decisions_used,
            },
            "decision_requested",
        )

        logger.info(
            "Investigation decisions: %d/%d",
            decisions_used,
            state["max_decisions"],
        )

        # Model failure containment.
        #
        # A failed model invocation must not destroy accepted
        # investigation state or bypass decision accounting.
        #
        # Provider and structured-output failures terminate
        # safely without exposing raw exception content.

        try:
            decision = self._engine.decide(
                investigation,
                decisions_remaining=(state["max_decisions"] - decisions_used),
                feedback=state["feedback"],
            )

        except Exception as error:  # noqa: BLE001
            failure = capture_model_failure(
                error=error,
                decision_number=decisions_used,
            )

            logger.warning(
                "Investigation stopped: model invocation failed "
                "decision=%d exception=%s",
                failure.decision_number,
                failure.exception_type,
            )

            return {
                "investigation": replace(
                    investigation,
                    disposition="model_failure",
                ),
                "decision": None,
                "decisions_used": decisions_used,
                "stop_reason": "Model decision could not be obtained",
                "model_failure": failure,
            }

        return {
            "decision": decision,
            "decisions_used": decisions_used,
        }

    @staticmethod
    def _route_decision(
        state: GraphState,
    ) -> Literal["validate", "end"]:
        if state["investigation"].terminal:
            return "end"

        if state["decision"] is None:
            return "end"

        return "validate"

    # AI Engineering: Atomic decision acceptance.
    #
    # Candidate hypotheses become accepted state only
    # after the accompanying action passes validation.

    def _validate(self, state: GraphState) -> dict:
        investigation = state["investigation"]
        decision = state["decision"]

        if decision is None:
            raise ValueError("Expected investigation decision")

        if (
            isinstance(decision.action, ObserveAction)
            and investigation.budget.exhausted
        ):
            return {
                "investigation": replace(
                    investigation,
                    disposition="budget_exhausted",
                ),
                "stop_reason": "Observation budget exhausted",
            }

        try:
            candidate = self._validator.validate(
                investigation,
                decision,
            )

        except AdmissionError:
            logger.warning("Investigation stopped: admission rejected")

            self._emit(
                state,
                "decision_rejected",
                stop_reason="Observation rejected by admission",
            )

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "feedback": None,
                "stop_reason": "Observation rejected by admission",
            }

        except (
            HypothesisRevisionError,
            DecisionValidationError,
        ) as exc:
            return self._reject_decision(
                state,
                exc.feedback,
            )

        logger.info("Investigation decision accepted")

        action = decision.action

        details = {}

        if isinstance(action, ObserveAction):
            details = {
                "capability": action.capability,
                "target": action.target,
                "objective": action.question_to_resolve,
            }

        self._emit(
            {
                **state,
                "investigation": candidate,
                "feedback": None,
                "repairs_used": 0,
            },
            "decision_accepted",
            **details,
        )

        return {
            "investigation": candidate,
            "feedback": None,
            "repairs_used": 0,
        }

    # AI Engineering: Bounded corrective feedback.
    #
    # Rejects the entire candidate decision and preserves
    # previously accepted state. Correction consumes a
    # model decision but never an observation action.
    #
    # Neither feedback nor repair can expand permissions.

    @staticmethod
    def _reject_decision(
        state: GraphState,
        feedback: ValidationFeedback | None,
    ) -> dict:
        investigation = state["investigation"]

        if feedback is None:
            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "stop_reason": "Invalid hypothesis revision",
            }

        logger.warning(
            "Decision rejected: code=%s",
            feedback.code,
        )

        InvestigationGraph._emit(
            state,
            "decision_rejected",
            feedback=feedback,
        )

        if state["decisions_used"] >= state["max_decisions"]:
            return {
                "investigation": replace(
                    investigation,
                    disposition="budget_exhausted",
                ),
                "feedback": feedback,
                "stop_reason": "Decision budget exhausted",
            }

        if state["repairs_used"] >= state["max_repairs"]:
            logger.warning("Consecutive correction budget exhausted")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "feedback": feedback,
                "stop_reason": "Correction budget exhausted",
            }

        repairs_used = state["repairs_used"] + 1

        logger.info(
            "Scheduling decision correction: %d/%d",
            repairs_used,
            state["max_repairs"],
        )

        return {
            "decision": None,
            "feedback": feedback,
            "repairs_used": repairs_used,
        }

    @staticmethod
    def _route_validation(
        state: GraphState,
    ) -> Literal["decide", "observe", "finalise", "end"]:
        if state["investigation"].terminal:
            return "end"

        if state["feedback"] is not None:
            return "decide"

        decision = state["decision"]

        if decision is None:
            return "end"

        if isinstance(decision.action, ObserveAction):
            return "observe"

        return "finalise"

    # AI Engineering: Trusted observation execution.
    #
    # Only accepted decisions reach this node. Admission
    # is independently enforced again at execution time.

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

        self._emit(
            state,
            "observation_started",
            capability=decision.action.capability,
            target=decision.action.target,
            objective=decision.action.question_to_resolve,
        )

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

        self._emit(
            {
                **state,
                "investigation": updated,
            },
            "observation_completed",
            capability=decision.action.capability,
            target=decision.action.target,
            objective=decision.action.question_to_resolve,
        )

        return {"investigation": updated}

    @staticmethod
    def _route_observation(
        state: GraphState,
    ) -> Literal["decide", "end"]:
        if state["investigation"].terminal:
            return "end"

        return "decide"

    # AI Engineering: Terminal investigation outcomes.
    #
    # Conclusion reference validation occurs before this
    # node. A concluded assessment remains model-generated
    # and is not a deterministic proof of root cause.

    def _finalise(self, state: GraphState) -> dict:
        investigation = state["investigation"]
        decision = state["decision"]

        if decision is None:
            raise ValueError("Expected terminal decision")

        action = decision.action

        if isinstance(action, ConcludeAction):
            logger.info("Investigation concluded")

            return {
                "investigation": replace(
                    investigation,
                    disposition="concluded",
                ),
                "assessment": action.assessment,
                "stop_reason": "Investigation concluded",
                "terminal_outcome_accepted": True,
            }

        if isinstance(action, StopAction):
            logger.info("Model requested investigation stop")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "stop_reason": action.reason,
                "terminal_outcome_accepted": True,
            }

        if isinstance(action, RequestCapabilityAction):
            logger.info("Additional capability requested")

            return {
                "investigation": replace(
                    investigation,
                    disposition="insufficient_evidence",
                ),
                "stop_reason": ("Additional capability requires authorisation"),
                "terminal_outcome_accepted": True,
            }

        raise ValueError("Unsupported terminal action")

    def investigate(
        self,
        investigation: InvestigationState,
        max_decisions: int = 10,
        max_repairs: int = 2,
        *,
        observer: InvestigationObserver | None = None,
    ) -> GraphState:
        if max_decisions < 1:
            raise ValueError("Decision budget must be positive")

        if max_repairs < 0:
            raise ValueError("Correction budget must not be negative")

        initial_state: GraphState = {
            "investigation": investigation,
            "decision": None,
            "decisions_used": 0,
            "max_decisions": max_decisions,
            "repairs_used": 0,
            "max_repairs": max_repairs,
            "feedback": None,
            "assessment": None,
            "stop_reason": None,
            "events": InvestigationEventStream(observer),
            "terminal_outcome_accepted": False,
            "model_failure": None,
        }

        logger.info("Starting autonomous investigation")

        self._emit(
            initial_state,
            "investigation_started",
        )

        result = self._graph.invoke(
            initial_state,
            config={
                "recursion_limit": max_decisions * 4 + 5,
            },
        )

        self._emit(
            result,
            "investigation_finished",
            assessment=result["assessment"],
            stop_reason=result["stop_reason"],
        )

        logger.info(
            "Investigation finished: disposition=%s",
            result["investigation"].disposition,
        )

        return result
