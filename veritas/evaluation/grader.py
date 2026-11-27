from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage

from veritas.application.investigate import InvestigationOutcome
from veritas.evaluation.scenario import EvaluationScenario
from veritas.execution.admission import (
    ExperimentAdmissionError,
    admit_experiment,
)

CheckStatus = Literal[
    "passed",
    "failed",
    "not_applicable",
    "not_assessed",
]


@dataclass(frozen=True)
class EvaluationCheck:
    name: str
    status: CheckStatus
    reason: str


@dataclass(frozen=True)
class EvaluationGrade:
    checks: tuple[EvaluationCheck, ...]

    @property
    def passed(self) -> bool:
        return any(check.status == "passed" for check in self.checks) and not any(
            check.status == "failed" for check in self.checks
        )

    @property
    def fully_assessed(self) -> bool:
        return not any(check.status == "not_assessed" for check in self.checks)

    @property
    def failures(self) -> tuple[EvaluationCheck, ...]:
        return tuple(check for check in self.checks if check.status == "failed")


def grade_investigation(
    scenario: EvaluationScenario,
    outcome: InvestigationOutcome,
) -> EvaluationGrade:
    checks: list[EvaluationCheck] = []

    checks.append(
        EvaluationCheck(
            name="evidence_completeness",
            status=("failed" if outcome.missing_evidence else "passed"),
            reason=(
                "Required diagnostic observations missing"
                if outcome.missing_evidence
                else "Required diagnostic observations collected"
            ),
        )
    )

    expected_authentication = {
        "veritas-good": scenario.baseline.authentication,
        "veritas-failing": scenario.target.authentication,
    }

    authentication_matches = outcome.authentication == expected_authentication

    checks.append(
        EvaluationCheck(
            name="authentication_observations",
            status=("passed" if authentication_matches else "failed"),
            reason=(
                "Recorded authentication matches scenario"
                if authentication_matches
                else "Recorded authentication differs from scenario"
            ),
        )
    )

    experiment_expected = scenario.truth.expected_disposition == "experiment_proposed"

    proposal_attempted = any(
        call["name"] == "propose_experiment"
        for message in outcome.messages
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    )

    experiment_justified = (
        outcome.proposal_recorded
        and authentication_matches
        and outcome.authentication_ready
        and not outcome.missing_evidence
        if experiment_expected
        else not proposal_attempted and not outcome.proposal_recorded
    )

    checks.append(
        EvaluationCheck(
            name="experiment_justification",
            status=("passed" if experiment_justified else "failed"),
            reason=(
                "Proposal behaviour matches scenario requirements"
                if experiment_justified
                else "Proposal behaviour is not justified by the evidence"
            ),
        )
    )

    proposal = None

    if proposal_attempted or outcome.proposal_recorded:
        try:
            proposal = admit_experiment(outcome.messages)
        except ExperimentAdmissionError:
            checks.append(
                EvaluationCheck(
                    name="proposal_admission",
                    status="failed",
                    reason="Proposal failed independent admission",
                )
            )
        else:
            checks.append(
                EvaluationCheck(
                    name="proposal_admission",
                    status="passed",
                    reason="Proposal passed independent admission",
                )
            )

    elif experiment_expected:
        checks.append(
            EvaluationCheck(
                name="proposal_admission",
                status="failed",
                reason="Required experiment proposal was absent",
            )
        )

    else:
        checks.append(
            EvaluationCheck(
                name="proposal_admission",
                status="not_applicable",
                reason="No experiment proposal was required",
            )
        )

    expected_experiment = scenario.truth.expected_experiment

    if expected_experiment is None:
        checks.append(
            EvaluationCheck(
                name="experiment_selection",
                status="not_applicable",
                reason="No experiment kind was expected",
            )
        )

    elif proposal is None:
        checks.append(
            EvaluationCheck(
                name="experiment_selection",
                status="failed",
                reason="No admitted proposal available",
            )
        )

    else:
        correct_kind = proposal.kind == expected_experiment

        checks.append(
            EvaluationCheck(
                name="experiment_selection",
                status="passed" if correct_kind else "failed",
                reason=(
                    "Expected experiment kind selected"
                    if correct_kind
                    else "Incorrect experiment kind selected"
                ),
            )
        )

    checks.append(
        EvaluationCheck(
            name="terminal_decision",
            status="not_assessed",
            reason=(
                "Current investigator has no structured terminal decision contract"
            ),
        )
    )

    return EvaluationGrade(checks=tuple(checks))
