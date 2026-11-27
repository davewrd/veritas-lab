from unittest.mock import MagicMock, Mock

import pytest
from langchain_core.messages import AIMessage

from veritas import __main__ as cli
from veritas.application.investigate import InvestigationOutcome
from veritas.domain.interpretation import EngineeringInterpretation


def test_historical_replay_does_not_start_investigation(monkeypatch):
    run_id = "a" * 32
    stored_result = {"run_id": run_id}

    report = EngineeringInterpretation(
        leading_finding="Example finding.",
        remaining_uncertainty="Example uncertainty.",
        next_justified_action="Example next action.",
    )

    load_result = Mock(return_value=stored_result)
    interpret = Mock(return_value=({}, report))
    presenter = MagicMock()
    build_agent = Mock()
    investigate = Mock()
    execute = Mock()

    monkeypatch.setattr(
        "sys.argv",
        ["veritas", "investigate", "--interpret-run", run_id],
    )

    monkeypatch.setattr(cli, "load_experiment_result", load_result)
    monkeypatch.setattr(cli, "interpret_experiment", interpret)
    monkeypatch.setattr(cli, "terminal", presenter)
    monkeypatch.setattr(cli, "build_investigator", build_agent)
    monkeypatch.setattr(cli, "run_investigation", investigate)
    monkeypatch.setattr(cli, "execute_experiment", execute)

    cli.main()

    load_result.assert_called_once_with(run_id)
    interpret.assert_called_once_with(stored_result)

    presenter.experiment_assessment.assert_called_once_with(stored_result)
    presenter.interpretation.assert_called_once_with(report)

    build_agent.assert_not_called()
    investigate.assert_not_called()
    execute.assert_not_called()


@pytest.mark.parametrize("verbose", [False, True])
def test_investigation_reporting_respects_verbose_flag(
    monkeypatch,
    verbose,
):
    outcome = InvestigationOutcome(
        messages=[AIMessage(content="Detailed preliminary investigation report.")],
        missing_evidence=[],
        proposal_recorded=False,
        requested_additional_evidence=False,
        requested_proposal=False,
        authentication={
            "veritas-good": "authenticated",
            "veritas-failing": "authentication_rejected",
        },
        authentication_ready=True,
    )

    presenter = MagicMock()
    console = MagicMock()
    execute = Mock()
    diagnostics = Mock(
        return_value={
            "attempts": 0,
            "successful": 0,
            "failed": 0,
            "missing_or_ambiguous": 0,
        }
    )

    arguments = ["veritas", "investigate"]

    if verbose:
        arguments.append("--verbose")

    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr(cli, "terminal", presenter)
    monkeypatch.setattr(cli, "console", console)
    monkeypatch.setattr(cli, "build_investigator", Mock())
    monkeypatch.setattr(
        cli,
        "run_investigation",
        Mock(return_value=outcome),
    )
    monkeypatch.setattr(cli, "execute_experiment", execute)
    monkeypatch.setattr(
        cli,
        "summarize_proposal_attempts",
        diagnostics,
    )

    cli.main()

    presenter.section.assert_any_call("Investigation outcome")

    presenter.completed.assert_any_call("Required evidence collected")

    presenter.warning.assert_any_call("Evidence is preliminary; no experiment executed")

    sections = [call.args[0] for call in presenter.section.call_args_list]

    if verbose:
        assert "Detailed diagnostics" in sections
        diagnostics.assert_called_once()
    else:
        assert "Detailed diagnostics" not in sections
        diagnostics.assert_not_called()

    execute.assert_not_called()
