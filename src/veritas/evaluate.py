"""Application entry point for behavioural evaluation campaigns.

Composes evaluation datasets, model construction, campaign
execution and presentation independently of the investigator.
"""

import os
from pathlib import Path
from uuid import uuid4

from veritas.application.decision_engine import SYSTEM_PROMPT
from veritas.application.prompts import PREMISE_VERIFICATION_PROMPT
from veritas.evaluation.campaign import run_campaign
from veritas.evaluation.judge import SemanticJudge
from veritas.evaluation.persistence import (
    EvaluationStore,
    capture_judge_configuration,
    capture_model_configuration,
    capture_source_revision,
)
from veritas.evaluation.runner import EvaluationTrial
from veritas.evaluation.suites.paperless.cases import (
    EVALUATION_CASES,
)
from veritas.evaluation.suites.paperless.operational import (
    OPERATIONAL_CASES,
)
from veritas.models import build_judge_model, build_model
from veritas.presentation.evaluation import EvaluationPresenter


def run_evaluation(
    *,
    suite: str,
    case_id: str | None = None,
    trials_per_case: int = 1,
) -> int:
    """Execute a selected behavioural evaluation campaign."""

    presenter = EvaluationPresenter()

    prompt_variant = os.getenv("VERITAS_PROMPT", "original")

    if prompt_variant == "original":
        system_prompt = SYSTEM_PROMPT

    elif prompt_variant == "premise-verification":
        system_prompt = SYSTEM_PROMPT + "\n\n" + PREMISE_VERIFICATION_PROMPT

    else:
        presenter.error(f"Unknown prompt variant: {prompt_variant}")
        return 1

    if suite == "paperless":
        cases = EVALUATION_CASES

    elif suite == "paperless-docker":
        if case_id is None:
            presenter.error("Docker evaluation requires an explisictly selected case.")
            return 1

        cases = OPERATIONAL_CASES

    else:
        presenter.error(f"Unsupported evaluation suite: {suite}")
        return 1

    if trials_per_case < 1:
        presenter.error("Trials per case must be positive")
        return 1

    if case_id is not None:
        cases = tuple(case for case in cases if case.case_id == case_id)

    if not cases:
        presenter.error(f"Unknown evaluation case: {case_id}")
        return 1

    campaign_id = uuid4().hex

    max_actions = 8
    max_decisions = 12
    max_repairs = 2

    store = EvaluationStore(
        root=Path(".veritas-private/evaluations"),
        campaign_id=campaign_id,
    )

    store.start_campaign(
        suite=suite,
        cases=cases,
        trials_per_case=trials_per_case,
        model_configuration={
            **capture_model_configuration(),
            "prompt_variant": prompt_variant,
            "system_prompt": system_prompt,
        },
        judge_configuration=capture_judge_configuration(),
        source_revision=capture_source_revision(),
        max_actions=max_actions,
        max_decisions=max_decisions,
        max_repairs=max_repairs,
    )

    presenter.start_campaign(
        suite=suite,
        cases=cases,
        trials_per_case=trials_per_case,
    )

    def on_trial_completed(trial: EvaluationTrial) -> None:
        store.save_trial(trial)
        presenter.present_trial(trial)

    try:
        judge = SemanticJudge(build_judge_model())

        campaign = run_campaign(
            suite=suite,
            cases=cases,
            model_factory=build_model,
            system_prompt=system_prompt,
            judge=judge,
            trials_per_case=trials_per_case,
            max_actions=max_actions,
            max_decisions=max_decisions,
            max_repairs=max_repairs,
            observer=on_trial_completed,
            campaign_id=campaign_id,
            attempt_observer=store.save_attempt,
        )

        store.finish_campaign(campaign)

    except Exception as error:  # noqa: BLE001
        store.fail_campaign(
            error_type=type(error).__name__,
        )

        presenter.error(f"Evaluation campaign interrupted: {type(error).__name__}")

        presenter.present_artifact_location(store.directory)

        return 1

    presenter.present_campaign(campaign)

    presenter.present_artifact_location(store.directory)

    if any(
        grade.status == "fail"
        for trial in campaign.trials
        for grade in trial.report.grades
    ):
        return 1

    if campaign.complete_trials != campaign.total_trials:
        return 3

    return 0
