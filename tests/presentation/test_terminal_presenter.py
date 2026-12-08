from io import StringIO

import pytest
from rich.console import Console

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
