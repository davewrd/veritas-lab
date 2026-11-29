from unittest.mock import Mock
from uuid import uuid4

from langchain_core.messages import ToolMessage

from veritas.presentation.agent_activity import AgentActivityHandler


def test_model_activity_is_reported():
    terminal = Mock()
    handler = AgentActivityHandler(terminal)
    run_id = uuid4()

    handler.on_chat_model_start({}, [], run_id=run_id)
    handler.on_llm_end(None, run_id=run_id)

    terminal.pending.assert_called_once_with("Awaiting model decision")

    terminal.completed.assert_called_once()

    message = terminal.completed.call_args.args[0]

    assert message.startswith("Model response received")


def test_tool_activity_is_reported():
    terminal = Mock()
    handler = AgentActivityHandler(terminal)
    run_id = uuid4()

    handler.on_tool_start(
        {"name": "inspect_services"},
        "",
        run_id=run_id,
        inputs={"environment": "veritas-failing"},
    )

    handler.on_tool_end(None, run_id=run_id)

    terminal.pending.assert_called_once_with("Executing tool: inspect_services")

    terminal.detail.assert_called_once_with(
        "Environment",
        "veritas-failing",
    )

    message = terminal.completed.call_args.args[0]

    assert message.startswith("inspect_services: returned")


def test_tool_failure_does_not_report_completion():
    terminal = Mock()
    handler = AgentActivityHandler(terminal)
    run_id = uuid4()

    handler.on_tool_start(
        {"name": "inspect_services"},
        "",
        run_id=run_id,
    )

    handler.on_tool_error(
        RuntimeError("Sensitive exception details"),
        run_id=run_id,
    )

    terminal.failed.assert_called_once()
    terminal.completed.assert_not_called()

    message = terminal.failed.call_args.args[0]

    assert "execution failed" in message
    assert "Sensitive exception details" not in message


def test_tool_error_message_is_not_reported_as_success():
    terminal = Mock()
    handler = AgentActivityHandler(terminal)
    run_id = uuid4()

    handler.on_tool_start(
        {"name": "inspect_services"},
        "",
        run_id=run_id,
    )

    handler.on_tool_end(
        ToolMessage(
            content="Sensitive diagnostic output",
            tool_call_id="example",
            status="error",
        ),
        run_id=run_id,
    )

    terminal.failed.assert_called_once()
    terminal.completed.assert_not_called()


def test_raw_tool_data_is_not_rendered():
    terminal = Mock()
    handler = AgentActivityHandler(terminal)
    run_id = uuid4()

    handler.on_tool_start(
        {"name": "inspect_services"},
        "sensitive-password",
        run_id=run_id,
        inputs={
            "environment": "unrecognised-sensitive-value",
            "password": "sensitive-password",
        },
    )

    handler.on_tool_end(
        "sensitive-diagnostic-output",
        run_id=run_id,
    )

    rendered_calls = str(terminal.mock_calls)

    assert "sensitive-password" not in rendered_calls
    assert "unrecognised-sensitive-value" not in rendered_calls
    assert "sensitive-diagnostic-output" not in rendered_calls


def test_interleaved_tool_invocations_are_correlated():
    terminal = Mock()
    handler = AgentActivityHandler(terminal)

    first_id = uuid4()
    second_id = uuid4()

    handler.on_tool_start(
        {"name": "inspect_services"},
        "",
        run_id=first_id,
    )

    handler.on_tool_start(
        {"name": "read_service_logs"},
        "",
        run_id=second_id,
    )

    handler.on_tool_end(None, run_id=second_id)
    handler.on_tool_end(None, run_id=first_id)

    calls = terminal.completed.call_args_list

    assert calls[0].args[0].startswith("read_service_logs: returned")

    assert calls[1].args[0].startswith("inspect_services: returned")
