from io import StringIO

import pytest
from rich.console import Console

from veritas.domain.interpretation import EngineeringInterpretation
from veritas.presentation.terminal import TerminalPresenter


def test_banner_contains_branding():
    output = StringIO()
    console = Console(file=output, width=120)
    presenter = TerminalPresenter(console=console)

    presenter.banner()

    rendered = output.getvalue()

    assert "V E R I T A S" in rendered
    assert "Autonomous Engineering Investigator" in rendered


@pytest.mark.parametrize(
    ("terminal_width", "expected_width"),
    [
        (240, 100),
        (160, 100),
        (100, 100),
        (80, 80),
        (60, 60),
    ],
)
def test_presentation_width(terminal_width, expected_width):
    console = Console(width=terminal_width)
    presenter = TerminalPresenter(console=console)

    assert presenter.width == expected_width


def test_custom_maximum_width():
    console = Console(width=200)
    presenter = TerminalPresenter(console=console, max_width=90)

    assert presenter.width == 90


@pytest.mark.parametrize("width", [0, -1])
def test_invalid_maximum_width_is_rejected(width):
    with pytest.raises(ValueError):
        TerminalPresenter(max_width=width)


@pytest.mark.parametrize("terminal_width", [60, 240])
def test_rendered_output_respects_width(terminal_width):
    output = StringIO()
    console = Console(
        file=output,
        width=terminal_width,
        color_system=None,
    )
    presenter = TerminalPresenter(console=console)

    presenter.banner()
    presenter.section("Investigation")
    presenter.completed("Application services discovered")
    presenter.detail("Evidence", "Long operational observation " * 20)

    lines = output.getvalue().splitlines()

    assert lines
    assert max(len(line) for line in lines) <= presenter.width


def test_stage_statuses():
    output = StringIO()
    console = Console(file=output, width=100)
    presenter = TerminalPresenter(console=console)

    presenter.pending("Collecting evidence")
    presenter.completed("Evidence collected")
    presenter.warning("Evidence incomplete")
    presenter.failed("Experiment rejected")

    rendered = output.getvalue()

    assert "○  Collecting evidence" in rendered
    assert "✓  Evidence collected" in rendered
    assert "!  Evidence incomplete" in rendered
    assert "✗  Experiment rejected" in rendered


def test_dynamic_content_is_rendered_as_literal_text():
    output = StringIO()
    console = Console(file=output, width=100)
    presenter = TerminalPresenter(console=console)

    presenter.detail("Observation", "[red]Application error[/red]")

    assert "[red]Application error[/red]" in output.getvalue()


@pytest.fixture
def successful_experiment_result() -> dict:
    return {
        "run_id": "a" * 32,
        "scope": "miniflux_application_recovery",
        "control": {
            "status": "completed",
            "baseline_auth": "authentication_rejected",
            "final_auth": "authentication_rejected",
            "initial_users": 3,
            "final_users": 3,
            "application_readiness": "failed",
            "application_diagnostics": {
                "reason": "application_exited",
            },
            "cleanup": "completed",
        },
        "treatment": {
            "status": "completed",
            "baseline_auth": "authentication_rejected",
            "final_auth": "authenticated",
            "initial_users": 3,
            "final_users": 3,
            "application_readiness": "ready",
            "application_diagnostics": {
                "reason": "http_200",
            },
            "cleanup": "completed",
        },
    }


def render_assessment(result: dict, width: int = 120) -> str:
    output = StringIO()

    console = Console(
        file=output,
        width=width,
        color_system=None,
    )

    presenter = TerminalPresenter(console=console)
    presenter.experiment_assessment(result)

    return output.getvalue()


def test_successful_experiment_assessment(
    successful_experiment_result,
):
    rendered = render_assessment(successful_experiment_result)

    assert "Application readiness recovery verified" in rendered
    assert "Original failure reproduced" in rendered
    assert "Authentication contrast established" in rendered
    assert "Authenticated" in rendered
    assert "Measured user counts preserved" in rendered
    assert "Experimental resources cleaned up" in rendered
    assert successful_experiment_result["run_id"] in rendered
    assert "data integrity remain unverified" in rendered


def test_readiness_recovery_with_incomplete_cleanup(
    successful_experiment_result,
):
    successful_experiment_result["treatment"]["cleanup"] = "failed"

    rendered = render_assessment(successful_experiment_result)

    assert "Readiness recovery supported" in rendered
    assert "other checks incomplete" in rendered
    assert "Experimental resources cleaned up: not verified" in rendered
    assert "Application readiness recovery verified" not in rendered


def test_database_contrast_without_readiness_recovery(
    successful_experiment_result,
):
    successful_experiment_result["treatment"]["application_readiness"] = "failed"

    successful_experiment_result["treatment"]["application_diagnostics"] = {
        "reason": "probe_failed"
    }

    rendered = render_assessment(successful_experiment_result)

    assert "Database contrast verified" in rendered
    assert "readiness not established" in rendered
    assert "Application readiness recovery verified" not in rendered


def test_invalid_experimental_reproduction(
    successful_experiment_result,
):
    successful_experiment_result["control"]["baseline_auth"] = "authenticated"

    rendered = render_assessment(successful_experiment_result)

    assert "Experiment verification incomplete" in rendered
    assert "Original failure reproduced: not verified" in rendered
    assert "Application readiness recovery verified" not in rendered


@pytest.mark.parametrize("terminal_width", [60, 80, 100, 240])
def test_assessment_respects_presentation_width(
    successful_experiment_result,
    terminal_width,
):
    rendered = render_assessment(
        successful_experiment_result,
        width=terminal_width,
    )

    lines = rendered.splitlines()

    assert lines
    assert max(len(line) for line in lines) <= min(terminal_width, 100)


def test_structured_interpretation_rendering():
    output = StringIO()
    console = Console(
        file=output,
        width=240,
        color_system=None,
    )

    presenter = TerminalPresenter(console=console)

    report = EngineeringInterpretation(
        leading_finding="Credential mismatch supported.",
        remaining_uncertainty="Full functionality unverified.",
        next_justified_action="Perform functional validation.",
    )

    presenter.interpretation(report)

    rendered = output.getvalue()

    assert "LEADING FINDING" in rendered
    assert "REMAINING UNCERTAINTY" in rendered
    assert "NEXT JUSTIFIED ACTION" in rendered

    assert report.leading_finding in rendered
    assert report.remaining_uncertainty in rendered
    assert report.next_justified_action in rendered

    assert max(len(line) for line in rendered.splitlines()) <= presenter.width


def test_operation_reports_completion():
    output = StringIO()
    console = Console(
        file=output,
        width=100,
        color_system=None,
    )

    presenter = TerminalPresenter(console=console)

    with presenter.operation(
        "Generating interpretation",
        "Interpretation generated",
    ):
        pass

    rendered = output.getvalue()

    assert "Generating interpretation" in rendered
    assert "Interpretation generated" in rendered


def test_operation_reports_and_propagates_failure():
    output = StringIO()
    console = Console(
        file=output,
        width=100,
        color_system=None,
    )

    presenter = TerminalPresenter(console=console)

    with (
        pytest.raises(ValueError, match="Synthetic failure"),
        presenter.operation(
            "Generating interpretation",
            "Interpretation generated",
        ),
    ):
        raise ValueError("Synthetic failure")

    rendered = output.getvalue()

    assert "Generating interpretation failed" in rendered
    assert "Interpretation generated" not in rendered
