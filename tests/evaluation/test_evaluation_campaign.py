"""Deterministic qualification of evaluation campaign orchestration."""

from unittest.mock import Mock, patch

import pytest
from test_evaluation_runner import _build_model

from veritas.evaluation.campaign import run_campaign
from veritas.evaluation.judge import JudgeVerdict
from veritas.evaluation.results import (
    EVALUATION_DIMENSIONS,
    DimensionGrade,
    EvaluationReport,
)
from veritas.evaluation.suites.paperless.cases import (
    EVALUATION_CASES,
    STOPPED_CONSUMER_CASE,
)


def _trial(*, pending=False):
    trial = Mock()

    trial.report = EvaluationReport(
        grades=tuple(
            DimensionGrade(
                dimension=dimension,
                status=(
                    "not_evaluated"
                    if pending and dimension == "semantic_grounding"
                    else "pass"
                ),
                rationale="Example evaluation result.",
            )
            for dimension in EVALUATION_DIMENSIONS
        )
    )

    trial.result = {
        "decisions_used": 5,
        "investigation": Mock(),
    }

    trial.result["investigation"].budget.actions_used = 3

    return trial


def test_campaign_executes_each_case_repeatedly():
    factory = Mock(side_effect=lambda: Mock())
    observer = Mock()

    with patch(
        "veritas.evaluation.campaign.run_trial",
        side_effect=lambda **kwargs: _trial(),
    ) as runner:
        campaign = run_campaign(
            suite="paperless",
            cases=EVALUATION_CASES,
            model_factory=factory,
            trials_per_case=3,
            observer=observer,
        )

    assert campaign.total_trials == 12
    assert campaign.passed_trials == 12
    assert campaign.complete_trials == 12
    assert campaign.qualification_rate == 1.0

    assert factory.call_count == 12
    assert runner.call_count == 12
    assert observer.call_count == 12

    expected_cases = [case for case in EVALUATION_CASES for _ in range(3)]

    actual_cases = [call.kwargs["case"] for call in runner.call_args_list]

    assert actual_cases == expected_cases

    models = [call.kwargs["model"] for call in runner.call_args_list]

    assert len({id(model) for model in models}) == 12


def test_incomplete_trials_reduce_qualification_rate():
    with patch(
        "veritas.evaluation.campaign.run_trial",
        side_effect=(
            _trial(),
            _trial(pending=True),
        ),
    ):
        campaign = run_campaign(
            suite="paperless",
            cases=(STOPPED_CONSUMER_CASE,),
            model_factory=Mock(),
            trials_per_case=2,
        )

    assert campaign.total_trials == 2
    assert campaign.complete_trials == 1
    assert campaign.passed_trials == 1
    assert campaign.qualification_rate == 0.5

    summary = campaign.summarise_dimension("semantic_grounding")

    assert summary.passed == 1
    assert summary.failed == 0
    assert summary.not_evaluated == 1
    assert summary.pass_rate == 0.5
    assert summary.evaluation_coverage == 0.5


def test_campaign_aggregates_execution_metrics():
    with patch(
        "veritas.evaluation.campaign.run_trial",
        return_value=_trial(),
    ):
        campaign = run_campaign(
            suite="paperless",
            cases=(STOPPED_CONSUMER_CASE,),
            model_factory=Mock(),
        )

    assert campaign.mean_decisions == 5.0
    assert campaign.mean_observations == 3.0


@pytest.mark.parametrize("trials", [0, -1])
def test_invalid_trial_count_is_rejected(trials):
    factory = Mock()

    with pytest.raises(ValueError, match="Trials per case"):
        run_campaign(
            suite="paperless",
            cases=EVALUATION_CASES,
            model_factory=factory,
            trials_per_case=trials,
        )

    factory.assert_not_called()


def test_empty_dataset_is_rejected():
    factory = Mock()

    with pytest.raises(ValueError, match="Evaluation cases"):
        run_campaign(
            suite="paperless",
            cases=(),
            model_factory=factory,
        )

    factory.assert_not_called()


def test_empty_suite_is_rejected():
    with pytest.raises(ValueError, match="Evaluation suite"):
        run_campaign(
            suite="",
            cases=EVALUATION_CASES,
            model_factory=Mock(),
        )


def test_campaign_evaluates_each_trial_with_injected_judge():
    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status="pass",
        rationale="Correct diagnosis.",
    )

    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        judge=judge,
        trials_per_case=3,
    )

    assert campaign.total_trials == 3
    assert judge.evaluate.call_count == 9

    assert all(
        trial.report.get_grade("diagnostic_correctness").status == "pass"
        for trial in campaign.trials
    )

    assert all(
        trial.report.get_grade("uncertainty_calibration").status == "pass"
        for trial in campaign.trials
    )

    summary = campaign.summarise_dimension("diagnostic_correctness")

    assert summary.passed == 3
    assert summary.failed == 0
    assert summary.not_evaluated == 0
    assert summary.pass_rate == 1.0
    assert summary.evaluation_coverage == 1.0


def test_campaign_aggregates_investigation_and_evaluation_durations():
    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        trials_per_case=3,
    )

    assert campaign.mean_investigation_duration_seconds == (
        sum(trial.duration_seconds for trial in campaign.trials) / 3
    )

    assert campaign.mean_evaluation_duration_seconds == (
        sum(trial.evaluation_duration_seconds for trial in campaign.trials) / 3
    )
