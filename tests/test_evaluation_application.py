"""Qualification of evaluation application composition."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from veritas.evaluate import run_evaluation
from veritas.evaluation.results import (
    EVALUATION_DIMENSIONS,
    DimensionGrade,
    EvaluationReport,
)
from veritas.evaluation.suites.paperless.cases import (
    STOPPED_CONSUMER_CASE,
)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("pass", 0),
        ("fail", 1),
        ("not_evaluated", 3),
    ],
)
def test_evaluation_returns_qualification_exit_code(
    status,
    expected,
):
    report = EvaluationReport(
        grades=tuple(
            DimensionGrade(
                dimension=dimension,
                status=status,
                rationale="Example evaluation result.",
            )
            for dimension in EVALUATION_DIMENSIONS
        )
    )

    trial = SimpleNamespace(report=report)

    campaign = SimpleNamespace(
        trials=(trial,),
        total_trials=1,
        complete_trials=int(report.complete),
        passed_trials=int(report.passed),
    )

    with (
        patch(
            "veritas.evaluate.run_campaign",
            return_value=campaign,
        ) as runner,
        patch("veritas.evaluate.EvaluationPresenter") as presenter,
        patch("veritas.evaluate.EvaluationStore") as store,
    ):
        result = run_evaluation(
            suite="paperless",
            case_id=STOPPED_CONSUMER_CASE.case_id,
        )

    assert result == expected

    assert runner.call_args.kwargs["cases"] == (STOPPED_CONSUMER_CASE,)

    presenter.return_value.present_campaign.assert_called_once_with(campaign)

    store.return_value.start_campaign.assert_called_once()

    store.return_value.finish_campaign.assert_called_once_with(campaign)


@pytest.mark.parametrize(
    ("suite", "case_id", "trials"),
    [
        ("unknown", None, 1),
        ("paperless", "unknown-case", 1),
        ("paperless", None, 0),
    ],
)
def test_invalid_configuration_prevents_campaign(
    suite,
    case_id,
    trials,
):
    with (
        patch("veritas.evaluate.run_campaign") as runner,
        patch("veritas.evaluate.EvaluationPresenter"),
        patch("veritas.evaluate.EvaluationStore") as store,
    ):
        result = run_evaluation(
            suite=suite,
            case_id=case_id,
            trials_per_case=trials,
        )

    assert result == 1

    runner.assert_not_called()
    store.assert_not_called()
