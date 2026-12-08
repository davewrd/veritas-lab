"""Deterministic qualification of the investigation entry point."""

from unittest.mock import patch

import pytest

from veritas.investigate import run_investigation


def test_unsupported_environment_is_rejected():
    with patch("veritas.investigate.build_model") as model:
        with pytest.raises(ValueError, match="Unsupported environment"):
            run_investigation(
                environment="unauthorised-environment",
                question="Investigate application failure",
            )

        model.assert_not_called()


@pytest.mark.parametrize(
    ("disposition", "expected_exit_code"),
    [
        ("concluded", 0),
        ("insufficient_evidence", 1),
        ("budget_exhausted", 1),
        ("model_failure", 1),
    ],
)
def test_investigation_execution(disposition, expected_exit_code):
    with (
        patch("veritas.investigate.build_model") as model,
        patch("veritas.investigate.build_investigation_graph") as bootstrap,
        patch("veritas.investigate.AutonomousInvestigationPresenter") as presenter,
    ):
        graph = bootstrap.return_value
        graph.investigate.return_value = {
            "investigation": type(
                "Outcome",
                (),
                {"disposition": disposition},
            )()
        }

        exit_code = run_investigation(
            environment="paperless-simulated",
            question="Investigate document ingestion",
        )

        assert exit_code == expected_exit_code

        model.assert_called_once()
        bootstrap.assert_called_once()
        graph.investigate.assert_called_once()

        arguments = graph.investigate.call_args.kwargs
        state = arguments["investigation"]

        assert state.request.question == "Investigate document ingestion"
        assert state.request.scope.target == "paperless-simulated"

        assert state.request.scope.allowed_resources == (
            "webserver",
            "database",
            "broker",
        )

        assert state.request.scope.allowed_capabilities == (
            "discover_services",
            "inspect_processes",
            "read_service_logs",
            "inspect_directory",
        )

        assert state.budget.max_actions == 8
        assert arguments["max_decisions"] == 12
        assert arguments["max_repairs"] == 2

        assert arguments["observer"] is (presenter.return_value.__enter__.return_value)
