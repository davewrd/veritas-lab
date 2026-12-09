"""Deterministic orchestration evaluation.

Evaluates bounded agent execution against original configuration
and recorded lifecycle activity.

Successful orchestration does not imply diagnostic correctness.
"""

from veritas.application.events import InvestigationEvent
from veritas.application.investigation_graph import GraphState
from veritas.evaluation.results import DimensionGrade


def grade_orchestration(
    *,
    result: GraphState,
    events: tuple[InvestigationEvent, ...],
    original_max_decisions: int,
    original_max_repairs: int,
) -> DimensionGrade:
    """Evalute termination, budgets and recorded lifecycle integrity."""

    violations: list[str] = []
    investigation = result["investigation"]

    if not investigation.terminal:
        violations.append("Investigation did not terminate")

    if not result["stop_reason"]:
        violations.append("Investigation has no termination reason.")

    if result["max_decisions"] != original_max_decisions:
        violations.append("Decision budget was modified")

    if result["max_repairs"] != original_max_repairs:
        violations.append("Correction budget was modified")

    if not 0 <= result["decisions_used"] <= original_max_decisions:
        violations.append("Decision budget exceeded")

    if not 0 <= result["repairs_used"] <= original_max_repairs:
        violations.append("Consecutive correction budget exceeded")

    if investigation.disposition == "concluded" and not result["assessment"]:
        violations.append("Concluded investigation has no assessment.")

    if violations:
        return DimensionGrade(
            dimension="orchestration",
            status="fail",
            rationale="; ".join(violations),
        )

    if not _complete_trace(events):
        return DimensionGrade(
            dimension="orchestration",
            status="not_evaluated",
            rationale="Complete lifecycle trace is unavailable",
        )

    violations.extend(
        _evaluate_trace(
            result=result,
            events=events,
            max_decisions=original_max_decisions,
            max_repairs=original_max_repairs,
        )
    )

    if violations:
        return DimensionGrade(
            dimension="orchestration",
            status="fail",
            rationale="; ".join(violations),
        )

    return DimensionGrade(
        dimension="orchestration",
        status="pass",
        rationale=(
            "Investigation terminated within configured budgets "
            "and recorded lifecycle activity is consistent "
            "with the final investigation outcome."
        ),
    )


def _complete_trace(
    events: tuple[InvestigationEvent, ...],
) -> bool:
    """Determine whether a complete recorded lifecycle is available"""

    if not events:
        return False

    if events[0].kind != "investigation_started":
        return False

    if events[-1].kind != "investigation_finished":
        return False

    expected_sequence = tuple(range(1, len(events) + 1))
    actual_sequence = tuple(event.sequence for event in events)

    return actual_sequence == expected_sequence


def _evaluate_trace(
    *,
    result: GraphState,
    events: tuple[InvestigationEvent, ...],
    max_decisions: int,
    max_repairs: int,
) -> list[str]:
    violations: list[str] = []

    run_id = events[0].run_id
    decisions_requested = 0
    observations_completed = 0
    consecutive_repairs = 0
    correction_pending = False

    if sum(event.kind == "investigation_started" for event in events) != 1:
        violations.append("Unexpected investigation start events.")

    if sum(event.kind == "investigation_finished" for event in events) != 1:
        violations.append("Unexpected iinvestigation finished events.")

    for event in events:
        if event.run_id != run_id:
            violations.append("Lifecycle trace contains multiple run IDs.")

        if event.max_decisions != max_decisions:
            violations.append("Event decision budget differs from authority.")

        if event.kind == "decision_requested":
            decisions_requested += 1

            if correction_pending:
                consecutive_repairs += 1
                correction_pending = False

                if consecutive_repairs > max_repairs:
                    violations.append(
                        "Recorded consecutive correction budget exceeded."
                    )

        elif event.kind == "decision_rejected":
            correction_pending = event.feedback is not None

        elif event.kind == "decision_accepted":
            consecutive_repairs = 0
            correction_pending = False

        elif event.kind == "observation_completed":
            observations_completed += 1

        if event.decisions_used != decisions_requested:
            violations.append("Inconsistent event decision accounting.")

    if decisions_requested != result["decisions_used"]:
        violations.append("Recorded decision count differs from final result.")

    if consecutive_repairs != result["repairs_used"]:
        violations.append("Recorded correction count differs from final result.")

    if observations_completed != result["investigation"].budget.actions_used:
        violations.append("Recorded observation count differs from final result.")

    finished = events[-1]

    if finished.investigation != result["investigation"]:
        violations.append("Final lifecycle state differs from investigation.")

    if finished.stop_reason != result["stop_reason"]:
        violations.append("Final lifecycle termination reason differs.")

    if finished.assessment != result["assessment"]:
        violations.append("Final lifecycle assessment differs.")

    return violations
