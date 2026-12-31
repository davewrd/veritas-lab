"""AI Engineering: Repeated behavioural evaluation campaigns.

Coordinates independent investigation trials against a controlled
evaluation dataset.

Separates campaign execution and aggregate performance measurement
from individual investigations, model providers and presentation.
"""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

from langchain_core.language_models import BaseChatModel

from veritas.application.decision_engine import SYSTEM_PROMPT
from veritas.evaluation.contracts import EvaluationCase
from veritas.evaluation.judge import SemanticJudge
from veritas.evaluation.results import EvaluationDimension
from veritas.evaluation.runner import AttemptObserver, EvaluationTrial, run_trial

ModelFactory = Callable[[], BaseChatModel]

TrialObserver = Callable[[EvaluationTrial], None]


@dataclass(frozen=True)
class DimensionSummary:
    """Aggregate results for one evaluation dimension."""

    dimension: EvaluationDimension
    passed: int
    failed: int
    not_evaluated: int

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.not_evaluated

    @property
    def pass_rate(self) -> float:
        if self.total == 0:
            return 0.0

        return self.passed / self.total

    @property
    def evaluation_coverage(self) -> float:
        if self.total == 0:
            return 0.0

        return (self.passed + self.failed) / self.total


@dataclass(frozen=True)
class EvaluationCampaign:
    """Aggregate outcome of repeated behavioural evaluation trials."""

    campaign_id: str
    suite: str
    trials_per_case: int
    trials: tuple[EvaluationTrial, ...]
    duration_seconds: float

    @property
    def total_trials(self) -> int:
        return len(self.trials)

    @property
    def passed_trials(self) -> int:
        return sum(trial.report.passed for trial in self.trials)

    @property
    def complete_trials(self) -> int:
        return sum(trial.report.complete for trial in self.trials)

    @property
    def qualification_rate(self) -> float:
        if not self.trials:
            return 0.0

        return self.passed_trials / self.total_trials

    @property
    def mean_decisions(self) -> float:
        if not self.trials:
            return 0.0

        return (
            sum(trial.result["decisions_used"] for trial in self.trials)
            / self.total_trials
        )

    @property
    def mean_observations(self) -> float:
        if not self.trials:
            return 0.0

        return (
            sum(
                trial.result["investigation"].budget.actions_used
                for trial in self.trials
            )
            / self.total_trials
        )

    @property
    def mean_investigation_duration_seconds(self) -> float:
        if not self.trials:
            return 0.0

        return sum(trial.duration_seconds for trial in self.trials) / self.total_trials

    @property
    def mean_evaluation_duration_seconds(self) -> float:
        if not self.trials:
            return 0.0

        return (
            sum(trial.evaluation_duration_seconds for trial in self.trials)
            / self.total_trials
        )

    def summarise_dimension(
        self,
        dimension: EvaluationDimension,
    ) -> DimensionSummary:
        grades = tuple(trial.report.get_grade(dimension) for trial in self.trials)

        return DimensionSummary(
            dimension=dimension,
            passed=sum(grade.status == "pass" for grade in grades),
            failed=sum(grade.status == "fail" for grade in grades),
            not_evaluated=sum(grade.status == "not_evaluated" for grade in grades),
        )


def run_campaign(
    *,
    suite: str,
    cases: tuple[EvaluationCase, ...],
    model_factory: ModelFactory,
    system_prompt: str = SYSTEM_PROMPT,
    judge: SemanticJudge | None = None,
    trials_per_case: int = 1,
    max_actions: int = 8,
    max_decisions: int = 12,
    max_repairs: int = 2,
    observer: TrialObserver | None = None,
    attempt_observer: AttemptObserver | None = None,
    campaign_id: str | None = None,
) -> EvaluationCampaign:
    """Execute independent trials against a selected evaluation dataset."""

    if not suite.strip():
        raise ValueError("Evaluation suite is required")

    if not cases:
        raise ValueError("Evaluation cases are required")

    if trials_per_case < 1:
        raise ValueError("Trials per case must be positive")

    if campaign_id is None:
        campaign_id = uuid4().hex

    trials: list[EvaluationTrial] = []

    started = perf_counter()

    for case in cases:
        for _ in range(trials_per_case):
            trial = run_trial(
                case=case,
                attempt_observer=attempt_observer,
                model=model_factory(),
                system_prompt=system_prompt,
                judge=judge,
                max_actions=max_actions,
                max_decisions=max_decisions,
                max_repairs=max_repairs,
            )

            trials.append(trial)

            if observer is not None:
                observer(trial)

    return EvaluationCampaign(
        campaign_id=campaign_id,
        suite=suite,
        trials_per_case=trials_per_case,
        trials=tuple(trials),
        duration_seconds=perf_counter() - started,
    )
