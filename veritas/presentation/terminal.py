from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter

from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from veritas.domain.assessment import assess_experiment
from veritas.execution.progress import ExperimentEvent
from veritas.experiments import ExperimentProposal

DEFAULT_MAX_WIDTH = 100

VERITAS_THEME = Theme(
    {
        "brand": "bold bright_cyan",
        "heading": "bold cyan",
        "success": "green",
        "warning": "yellow",
        "failure": "red",
        "muted": "dim",
        "detail": "white",
    }
)


class TerminalPresenter:
    """Render VERITAS investigation activity and findings."""

    def __init__(
        self,
        console: Console | None = None,
        max_width: int = DEFAULT_MAX_WIDTH,
    ) -> None:
        if max_width <= 0:
            raise ValueError("Presentation width must be positive")

        self.console = console if console is not None else Console()
        self.console.push_theme(VERITAS_THEME)
        self.max_width = max_width

    @property
    def width(self) -> int:
        return min(self.console.width, self.max_width)

    def render(self, renderable: object) -> None:
        """Render content within the presentation boundary."""
        self.console.print(renderable, width=self.width)

    @contextmanager
    def operation(
        self,
        message: str,
        success_message: str,
    ) -> Iterator[None]:
        """Display the progress and duration of a blocking operation."""

        self._stage("◆", message, "heading")

        started = perf_counter()

        try:
            with self.console.status(
                Text("Working...", style="heading"),
                spinner="dots",
            ):
                yield

        except Exception:
            elapsed = perf_counter() - started

            self.failed(f"{message} failed ({elapsed:.1f}s)")

            raise

        else:
            elapsed = perf_counter() - started

            self.completed(f"{success_message} ({elapsed:.1f}s)")

    def banner(
        self,
        subtitle: str = "Autonomous Engineering Investigator",
    ) -> None:
        content = Text()

        content.append("V E R I T A S\n", style="brand")
        content.append(subtitle, style="muted")

        self.console.print()

        self.render(
            Panel(
                content,
                border_style="cyan",
                padding=(1, 3),
            )
        )

    def section(self, title: str) -> None:
        self.console.print()

        self.render(
            Rule(
                Text(title.upper(), style="heading"),
                align="left",
                style="cyan",
            )
        )

    def pending(self, message: str) -> None:
        self._stage("○", message, "muted")

    def completed(self, message: str) -> None:
        self._stage("✓", message, "success")

    def warning(self, message: str) -> None:
        self._stage("!", message, "warning")

    def failed(self, message: str) -> None:
        self._stage("✗", message, "failure")

    def detail(self, label: str, value: str) -> None:
        content = Text("  ")
        content.append(f"{label}: ", style="muted")
        content.append(value, style="detail")

        self.render(content)

    def experiment_progress(
        self,
        event: ExperimentEvent,
    ) -> None:
        message = f"[{event.arm.upper()}] {event.message}"

        if event.status == "started":
            self.pending(message)
        elif event.status == "completed":
            self.completed(message)
        elif event.status == "failed":
            self.failed(message)

    def experiment_proposal(
        self,
        proposal: ExperimentProposal,
    ) -> None:
        content = Text()

        content.append(
            "LEADING HYPOTHESIS\n",
            style="heading",
        )
        content.append(proposal.hypothesis)

        content.append(
            "\n\nPROPOSED EXPERIMENT",
            style="heading",
        )
        content.append(proposal.kind)

        content.append(
            "\n\nHypothesis remains experimentally unverified.",
            style="warning",
        )

        self.render(
            Panel(
                content,
                title="Proposed Experiment",
                border_style="cyan",
                padding=(1, 2),
            )
        )

    def interpretation(self, report: str) -> None:
        """Render model-generated interpretation separately from findings."""

        self.section("AI interpretation")

        content = Text()

        sections = (
            (
                "LEADING FINDING",
                report.leading_finding,
                "heading",
            ),
            (
                "REMAINING UNCERTAINTY",
                report.remaining_uncertainty,
                "warning",
            ),
            (
                "NEXT JUSTIFIED ACTION",
                report.next_justified_action,
                "heading",
            ),
        )

        for heading, body, style in sections:
            content.append(f"{heading}\n", style=style)
            content.append(f"{body}\n\n")

        content.append(
            "AI-generated interpretation. Independent experimental "
            "findings remain authoritative.",
            style="muted",
        )

        self.render(
            Panel(
                content,
                title="Engineering interpretation",
                border_style="cyan",
                padding=(1, 2),
            )
        )

    def experiment_assessment(self, result: dict) -> None:
        """Render independently assessed experimental findings."""

        assessment = assess_experiment(result)

        control = result["control"]
        treatment = result["treatment"]

        table = Table(
            show_header=True,
            header_style="heading",
            box=None,
            expand=True,
            padding=(0, 1),
        )

        table.add_column("Measurement", ratio=2)
        table.add_column("Control", ratio=1)
        table.add_column("Treatment", ratio=1)

        for label, key in (
            ("Baseline authentication", "baseline_auth"),
            ("Final authentication", "final_auth"),
            ("Application readiness", "application_readiness"),
            ("Resource cleanup", "cleanup"),
        ):
            table.add_row(
                label,
                self._measurement(control.get(key, "unknown")),
                self._measurement(treatment.get(key, "unknown")),
            )

        table.add_row(
            "Measured user count",
            self._verification(assessment.checks["control_user_count_preserved"]),
            self._verification(assessment.checks["treatment_user_count_preserved"]),
        )

        findings = Text()

        for label, verified in (
            (
                "Original failure reproduced",
                assessment.reproduction_valid,
            ),
            (
                "Authentication contrast established",
                assessment.authentication_contrast_supported,
            ),
            (
                "Measured user counts preserved",
                assessment.user_counts_preserved,
            ),
            (
                "Application readiness recovery supported",
                assessment.application_recovery_supported,
            ),
            (
                "Experimental resources cleaned up",
                assessment.cleanup_completed,
            ),
        ):
            findings.append(
                "✓  " if verified else "!  ",
                style="success" if verified else "warning",
            )

            findings.append(f"{label}\n" if verified else f"{label}: not verified\n")

        findings.append(
            "\nComplete application functionality and comprehensive "
            "data integrity remain unverified.",
            style="warning",
        )

        if assessment.application_recovery_supported and assessment.overall_verified:
            heading = "Application readiness recovery verified"
            border_style = "green"

        elif assessment.application_recovery_supported:
            heading = "Readiness recovery supported — other checks incomplete"
            border_style = "yellow"

        elif assessment.overall_verified:
            heading = "Database contrast verified — readiness not established"
            border_style = "yellow"

        else:
            heading = "Experiment verification incomplete"
            border_style = "yellow"

        reference = Text()

        run_id = result.get("run_id")

        if run_id:
            reference.append(
                f"Run: {run_id}\n",
                style="muted",
            )

            reference.append(
                f"Evidence: .veritas-private/runs/{run_id}/result.json",
                style="muted",
            )

        else:
            reference.append(
                "Run reference unavailable",
                style="warning",
            )

        self.render(
            Panel(
                Group(
                    Text(
                        "Independent experimental assessment",
                        style="muted",
                    ),
                    Text(""),
                    table,
                    Text(""),
                    Text(
                        "INDEPENDENT VERIFICATION",
                        style="heading",
                    ),
                    Text(""),
                    findings,
                    Text(""),
                    reference,
                ),
                title=Text(heading, style="bold"),
                border_style=border_style,
                padding=(1, 2),
            )
        )

    @staticmethod
    def _measurement(value: str) -> Text:
        labels = {
            "authentication_rejected": ("Rejected", "failure"),
            "authenticated": ("Authenticated", "success"),
            "ready": ("Ready", "success"),
            "failed": ("Failed", "failure"),
            "completed": ("Completed", "success"),
            "not_tested": ("Not tested", "muted"),
            "unknown": ("Unknown", "warning"),
        }

        label, style = labels.get(
            value,
            (str(value), "warning"),
        )

        return Text(label, style=style)

    @staticmethod
    def _verification(verified: bool) -> Text:
        if verified:
            return Text("Verified", style="success")

        return Text("Not verified", style="warning")

    def _stage(
        self,
        symbol: str,
        message: str,
        style: str,
    ) -> None:
        content = Text("  ")
        content.append(f"{symbol}  ", style=style)
        content.append(message)

        self.render(content)
