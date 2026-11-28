from dataclasses import dataclass
from time import perf_counter

from veritas.evaluation.adapter import build_evaluation_tools
from veritas.evaluation.grader import (
    EvaluationGrade,
    grade_investigation,
)
from veritas.evaluation.scenario import EvaluationScenario
from veritas.miniflux.investigate import (
    InvestigationOutcome,
    run_investigation,
)
from veritas.miniflux.investigator import build_investigator


@dataclass(frozen=True)
class EvaluationTrial:
    scenario_id: str
    duration_seconds: float
    outcome: InvestigationOutcome
    grade: EvaluationGrade


def run_evaluation(
    scenario: EvaluationScenario,
) -> EvaluationTrial:
    """Evaluate the real investigator against a controlled scenario."""

    started = perf_counter()

    tools = build_evaluation_tools(scenario)

    agent = build_investigator(diagnostic_tools=tools)

    outcome = run_investigation(agent)

    grade = grade_investigation(
        scenario=scenario,
        outcome=outcome,
    )

    return EvaluationTrial(
        scenario_id=scenario.scenario_id,
        duration_seconds=perf_counter() - started,
        outcome=outcome,
        grade=grade,
    )
