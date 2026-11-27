from threading import Lock
from time import perf_counter
from typing import Any, override
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage

from veritas.presentation.terminal import TerminalPresenter

KNOWN_TOOLS = frozenset(
    {
        "inspect_services",
        "read_service_logs",
        "check_database_authentication",
        "propose_experiment",
    }
)

KNOWN_ENVIRONMENTS = frozenset(
    {
        "veritas-good",
        "veritas-failing",
    }
)


class AgentActivityHandler(BaseCallbackHandler):
    """Observe agent activity without exposing raw diagnostic data."""

    def __init__(self, terminal: TerminalPresenter) -> None:
        self.terminal = terminal
        self._models: dict[UUID, float] = {}
        self._tools: dict[UUID, tuple[str, float]] = {}
        self._lock = Lock()

    @override
    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._models[run_id] = perf_counter()
            self.terminal.pending("Awaiting model decision")

    @override
    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            started = self._models.pop(run_id, None)

            if started is not None:
                elapsed = perf_counter() - started

                self.terminal.completed(f"Model response received ({elapsed:.1f}s)")

    @override
    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            started = self._models.pop(run_id, None)

            if started is not None:
                self.terminal.failed("Model invocation failed")

    @override
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name")

        if not isinstance(name, str) or name not in KNOWN_TOOLS:
            name = "Unrecognised tool"

        with self._lock:
            self._tools[run_id] = (name, perf_counter())

            self.terminal.pending(f"Executing tool: {name}")

            environment = (inputs or {}).get("environment")

            if isinstance(environment, str) and environment in KNOWN_ENVIRONMENTS:
                self.terminal.detail("Environment", environment)

    @override
    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            activity = self._tools.pop(run_id, None)

            if activity is None:
                return

            name, started = activity
            elapsed = perf_counter() - started

            if isinstance(output, ToolMessage) and output.status == "error":
                self.terminal.failed(f"{name}: tool error ({elapsed:.1f}s)")
                return

            self.terminal.completed(f"{name}: returned ({elapsed:.1f}s)")

    @override
    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            activity = self._tools.pop(run_id, None)

            if activity is None:
                return

            name, started = activity
            elapsed = perf_counter() - started

            self.terminal.failed(f"{name}: execution failed ({elapsed:.1f}s)")
