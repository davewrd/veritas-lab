from unittest.mock import Mock

from veritas.evaluation import runner
from veritas.evaluation.scenarios import HEALTHY


def test_runner_connects_evaluation_components(
    monkeypatch,
):
    tools = [Mock()]
    agent = Mock()
    outcome = Mock()
    grade = Mock()

    build_tools = Mock(return_value=tools)
    build_agent = Mock(return_value=agent)
    investigate = Mock(return_value=outcome)
    evaluate = Mock(return_value=grade)

    monkeypatch.setattr(
        runner,
        "build_evaluation_tools",
        build_tools,
    )

    monkeypatch.setattr(
        runner,
        "build_investigator",
        build_agent,
    )

    monkeypatch.setattr(
        runner,
        "run_investigation",
        investigate,
    )

    monkeypatch.setattr(
        runner,
        "grade_investigation",
        evaluate,
    )

    trial = runner.run_evaluation(HEALTHY)

    build_tools.assert_called_once_with(HEALTHY)

    build_agent.assert_called_once_with(
        diagnostic_tools=tools,
    )

    investigate.assert_called_once_with(agent)

    evaluate.assert_called_once_with(
        scenario=HEALTHY,
        outcome=outcome,
    )

    assert trial.scenario_id == HEALTHY.scenario_id
    assert trial.outcome is outcome
    assert trial.grade is grade
    assert trial.duration_seconds >= 0
