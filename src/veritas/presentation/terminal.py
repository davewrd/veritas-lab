from collections.abc import Iterator
from contextlib import contextmanager
from time import perf_counter

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.theme import Theme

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
