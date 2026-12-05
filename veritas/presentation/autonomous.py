"""AI Engineering: Live investigation observability.

Projects authoritative investigation events into a
continuously updated terminal dashboard.

The presentation layer maintains display state only.
It does not control model reasoning, operational
admission, capability execution or investigation budgets.

Model assessments remain distinct from recorded evidence.
"""

from time import perf_counter

from rich.console import Group
from rich.constrain import Constrain
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from veritas.application.events import InvestigationEvent
from veritas.presentation.terminal import TerminalPresenter


class AutonomousInvestigationPresenter:
    def __init__(
        self,
        terminal: TerminalPresenter | None = None,
    ) -> None:
        self._terminal = terminal if terminal is not None else TerminalPresenter()

        self._started = 0.0
        self._live: Live | None = None
        self._event: InvestigationEvent | None = None
        self._activity = ""
        self._history: list[tuple[str, str, str]] = []

    # AI Engineering: Presentation lifecycle isolation.
    #
    # Rich owns the display lifecycle while the graph
    # independently owns the investigation lifecycle.

    def __enter__(self):
        self._started = perf_counter()
        self._event = None
        self._activity = "Initialising investigation..."
        self._history.clear()

        self._live = Live(
            get_renderable=self._render_dashboard,
            console=self._terminal.console,
            refresh_per_second=4,
            transient=True,
            screen=True,
        )

        self._live.start()

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._live is not None:
            self._live.stop()
            self._live = None

        if self._event is not None:
            self._terminal.render(self._render_dashboard())

    # AI Engineering: Event-driven display projection.
    #
    # Each event updates the presentation snapshot.
    # No additional model invocation is required.

    def __call__(
        self,
        event: InvestigationEvent,
    ) -> None:
        self._event = event

        match event.kind:
            case "investigation_started":
                self._activity = "Initialising investigation..."

            case "decision_requested":
                self._activity = (
                    "Requesting investigative decision "
                    f"{event.decisions_used}/{event.max_decisions}..."
                )

            case "decision_accepted":
                self._activity = "Investigation decision accepted"

            case "decision_rejected":
                if event.feedback is not None:
                    message = event.feedback.code
                else:
                    message = event.stop_reason or "Validation failed"

                self._history.append(
                    (
                        "!",
                        f"Decision {event.decisions_used} rejected",
                        message,
                    )
                )

                self._activity = "Decision rejected"

            case "observation_started":
                self._activity = f"Executing {event.capability} on {event.target}..."

            case "observation_completed":
                evidence = event.investigation.evidence[-1]

                symbol = "✓" if evidence.status == "observed" else "!"

                self._history.append(
                    (
                        symbol,
                        evidence.capability,
                        f"{evidence.target} · {evidence.status}",
                    )
                )

                self._activity = "Observation completed"

            case "investigation_finished":
                self._activity = event.stop_reason or "Investigation finished"

        if self._live is not None:
            self._live.refresh()

    def _render_dashboard(self):
        if self._event is None:
            return Text(
                "Initialising VERITAS...",
                style="heading",
            )

        event = self._event
        state = event.investigation

        sections = [
            self._banner(),
            Text(""),
            Text(
                state.request.question,
                style="bold",
            ),
            Text(
                f"Environment: {state.request.scope.target}",
                style="muted",
            ),
            Text(""),
            self._budgets(event),
            Text(""),
            self._activity_table(),
            Text(""),
        ]

        if state.terminal:
            sections.append(
                Text(
                    self._activity,
                    style=(
                        "success" if state.disposition == "concluded" else "warning"
                    ),
                )
            )
        else:
            sections.append(
                Spinner(
                    "dots",
                    text=Text(self._activity),
                    style="heading",
                )
            )

        if state.hypotheses:
            sections.extend(
                [
                    Text(""),
                    self._hypotheses(event),
                ]
            )

        if state.evidence:
            sections.extend(
                [
                    Text(""),
                    self._latest_evidence(event),
                ]
            )

        if state.terminal:
            sections.extend(
                [
                    Text(""),
                    self._outcome(event),
                ]
            )

        return Constrain(
            Group(*sections),
            width=self._terminal.width,
        )

    @staticmethod
    def _banner() -> Panel:
        content = Text()

        content.append(
            "V E R I T A S\n",
            style="brand",
        )

        content.append(
            "Autonomous Operational Investigator",
            style="muted",
        )

        return Panel(
            content,
            border_style="cyan",
            padding=(0, 2),
        )

    def _budgets(
        self,
        event: InvestigationEvent,
    ) -> Table:
        budget = event.investigation.budget
        elapsed = perf_counter() - self._started

        table = Table.grid(
            expand=True,
            padding=(0, 1),
        )

        table.add_column(width=16)
        table.add_column(ratio=1)
        table.add_column(width=10, justify="right")

        table.add_row(
            Text("Model decisions", style="heading"),
            ProgressBar(
                total=event.max_decisions,
                completed=event.decisions_used,
                complete_style="cyan",
            ),
            f"{event.decisions_used}/{event.max_decisions}",
        )

        table.add_row(
            Text("Observations", style="heading"),
            ProgressBar(
                total=budget.max_actions,
                completed=budget.actions_used,
                complete_style="cyan",
            ),
            f"{budget.actions_used}/{budget.max_actions}",
        )

        table.add_row(
            Text("Elapsed", style="muted"),
            Text(f"{elapsed:.1f}s"),
            "",
        )

        return table

    def _activity_table(self) -> Table:
        table = Table(
            title="Investigation activity",
            title_style="heading",
            header_style="heading",
            box=None,
            expand=True,
        )

        table.add_column("", width=2)
        table.add_column("Operation", ratio=2)
        table.add_column("Result", ratio=2)

        for symbol, operation, detail in self._history[-6:]:
            table.add_row(
                Text(
                    symbol,
                    style=("success" if symbol == "✓" else "warning"),
                ),
                Text(operation),
                Text(detail, style="muted"),
            )

        return table

    @staticmethod
    def _hypotheses(
        event: InvestigationEvent,
    ) -> Table:
        table = Table(
            title="Current hypotheses",
            title_style="heading",
            header_style="heading",
            box=None,
            expand=True,
        )

        table.add_column("ID", width=4)
        table.add_column("Hypothesis", ratio=1)
        table.add_column("Status", width=12)

        styles = {
            "unverified": "warning",
            "supported": "success",
            "weakened": "muted",
            "rejected": "failure",
        }

        for hypothesis in event.investigation.hypotheses:
            table.add_row(
                Text(hypothesis.hypothesis_id),
                Text(hypothesis.statement),
                Text(
                    hypothesis.status,
                    style=styles.get(
                        hypothesis.status,
                        "muted",
                    ),
                ),
            )

        return table

    @staticmethod
    def _latest_evidence(
        event: InvestigationEvent,
    ) -> Panel:
        evidence = event.investigation.evidence[-1]

        content = Text()

        content.append(
            f"{evidence.capability} · {evidence.target}\n\n",
            style="muted",
        )

        lines = evidence.content.splitlines()

        content.append("\n".join(lines[:6]))

        if len(lines) > 6:
            content.append(
                f"\n... {len(lines) - 6} more lines",
                style="muted",
            )

        border = {
            "observed": "cyan",
            "unavailable": "yellow",
            "error": "red",
        }.get(evidence.status, "yellow")

        return Panel(
            content,
            title="Latest operational evidence",
            border_style=border,
            padding=(0, 1),
        )

    @staticmethod
    def _outcome(
        event: InvestigationEvent,
    ) -> Panel:
        state = event.investigation
        content = Text()

        content.append(
            f"{state.disposition.upper()}\n\n",
            style="heading",
        )

        content.append(event.assessment or "No assessment established.")

        content.append(
            f"\n\nEvidence records: {len(state.evidence)}",
            style="muted",
        )

        content.append(
            "\nModel-generated assessment. Causality and recovery remain unverified.",
            style="warning",
        )

        return Panel(
            content,
            title="Investigation outcome",
            border_style=("green" if state.disposition == "concluded" else "yellow"),
            padding=(1, 2),
        )
