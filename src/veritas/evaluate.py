"""Application entry point for behavioural evaluation campaigns.

Composes evaluation datasets, model construction, campaign
execution and presentation independently of the investigator.
"""

from veritas.evaluation.campaign import run_campaign
from veritas.evaluation.suites.paperless.cases import (
    EVALUATION_CASES,
)
from veritas.models import build_model
from veritas.presentation.evaluation import EvaluationPresenter


def run_evaluation(
    *,
    suite: str,
    case_id: str | None = None,
    trials_per_case: int = 1,
) -> int:
    """Execute a selected behavioural evaluation campaign."""

    presenter = EvaluationPresenter()

    if suite != "paperless":
        presenter.error(f"Unsupported evaluation suite: {suite}")
        return 1

    if trials_per_case < 1:
        presenter.error("Trials per case must be positive")

    cases = EVALUATION_CASES

    if case_id is not None:
        cases = tuple(case for case in cases if case.case_id == case_id)

    if not cases:
        presenter.error(f"Unknown evaluation case: {case_id}")

    presenter.start_campaign(
        suite=suite,
        cases=cases,
        trials_per_case=trials_per_case,
    )

    campaign = run_campaign(
        suite=suite,
        cases=cases,
        model_factory=build_model,
        trials_per_case=trials_per_case,
        observer=presenter.present_trial,
    )

    presenter.present_campaign(campaign)

    if any(
        grade.status == "fail"
        for trial in campaign.trials
        for grade in trial.report.grades
    ):
        return 1

    if campaign.complete_trials != campaign.total_trials:
        return 3

    return 0
