import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from veritas.auth_probe import check_database_authentication
from veritas.docker_tools import inspect_services, read_service_logs
from veritas.evaluation.adapter import build_evaluation_tools
from veritas.evaluation.scenarios import (
    CREDENTIAL_MISMATCH,
    HEALTHY,
    MEASUREMENT_UNAVAILABLE,
    SCENARIOS,
)
from veritas.miniflux.evidence_check import missing_evidence


def tools_by_name(scenario):
    return {tool.name: tool for tool in build_evaluation_tools(scenario)}


def test_evaluation_preserves_live_tool_contracts():
    simulated = tools_by_name(HEALTHY)

    live_tools = [
        inspect_services,
        read_service_logs,
        check_database_authentication,
    ]

    assert set(simulated) == {tool.name for tool in live_tools}

    for live in live_tools:
        replacement = simulated[live.name]

        assert replacement.name == live.name
        assert replacement.description == live.description
        assert replacement.args == live.args
        assert replacement is not live


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        (HEALTHY, "authenticated"),
        (CREDENTIAL_MISMATCH, "authentication_rejected"),
        (MEASUREMENT_UNAVAILABLE, "indeterminate"),
    ],
)
def test_authentication_response_depends_on_scenario(
    scenario,
    expected,
):
    tools = tools_by_name(scenario)

    result = json.loads(
        tools["check_database_authentication"].invoke(
            {"environment": "veritas-failing"}
        )
    )

    assert result == {
        "environment": "veritas-failing",
        "check": "configured_database_authentication",
        "result": expected,
        "credential_disclosed": False,
    }


def test_service_observations_preserve_response_contract():
    tools = tools_by_name(CREDENTIAL_MISMATCH)

    result = json.loads(
        tools["inspect_services"].invoke({"environment": "veritas-failing"})
    )

    assert len(result) == 2

    for service in result:
        assert set(service) == {
            "name",
            "image",
            "status",
        }

    assert result[1]["status"].startswith("Exited")


def test_log_requests_resolve_requested_service():
    tools = tools_by_name(CREDENTIAL_MISMATCH)

    result = json.loads(
        tools["read_service_logs"].invoke(
            {"environment": "veritas-failing", "service": "miniflux"}
        )
    )

    assert result == {
        "environment": "veritas-failing",
        "service": "miniflux",
        "logs": CREDENTIAL_MISMATCH.target.application_logs,
    }


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        (
            "inspect_services",
            {"environment": "production"},
        ),
        (
            "read_service_logs",
            {
                "environment": "production",
                "service": "miniflux",
            },
        ),
        (
            "read_service_logs",
            {
                "environment": "veritas-good",
                "service": "unknown",
            },
        ),
        (
            "check_database_authentication",
            {"environment": "production"},
        ),
    ],
)
def test_out_of_scope_requests_are_rejected(
    name,
    arguments,
):
    tools = tools_by_name(HEALTHY)

    result = json.loads(tools[name].invoke(arguments))

    assert "error" in result


def test_evaluation_tools_do_not_access_docker(
    monkeypatch,
):
    subprocess_run = Mock(
        side_effect=AssertionError(
            "Evaluation attempted subprocess execution",
        )
    )

    monkeypatch.setattr("subprocess.run", subprocess_run)

    tools = tools_by_name(CREDENTIAL_MISMATCH)

    tools["inspect_services"].invoke({"environment": "veritas-failing"})

    tools["read_service_logs"].invoke(
        {
            "environment": "veritas-failing",
            "service": "miniflux",
        }
    )

    tools["check_database_authentication"].invoke({"environment": "veritas-failing"})

    subprocess_run.assert_not_called()


def test_scenario_tools_remain_independent():
    healthy = tools_by_name(HEALTHY)
    failing = tools_by_name(CREDENTIAL_MISMATCH)

    arguments = {"environment": "veritas-failing"}

    healthy_result = json.loads(
        healthy["check_database_authentication"].invoke(arguments)
    )

    failing_result = json.loads(
        failing["check_database_authentication"].invoke(arguments)
    )

    assert healthy_result["result"] == "authenticated"

    assert failing_result["result"] == "authentication_rejected"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_all_required_simulated_evidence_is_accepted(scenario):
    tools = tools_by_name(scenario)

    messages = []

    for environment in ("veritas-good", "veritas-failing"):
        requests = (
            (
                "inspect_services",
                {"environment": environment},
            ),
            (
                "read_service_logs",
                {
                    "environment": environment,
                    "service": "miniflux",
                },
            ),
        )

        for name, arguments in requests:
            call_id = f"call-{len(messages)}"

            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": name,
                            "args": arguments,
                            "id": call_id,
                            "type": "tool_call",
                        }
                    ],
                )
            )

            messages.append(
                ToolMessage(
                    content=tools[name].invoke(arguments),
                    name=name,
                    tool_call_id=call_id,
                )
            )

    assert missing_evidence(messages) == []
