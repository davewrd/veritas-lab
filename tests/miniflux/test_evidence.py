import json

from langchain_core.messages import AIMessage, ToolMessage

from veritas.miniflux.evidence_check import missing_evidence


def observation(name, environment, service, payload, call_id):
    args = {"environment": environment}

    if service:
        args["service"] = service

    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "name": name,
                "args": args,
            }
        ],
    )

    result = ToolMessage(
        content=json.dumps(payload),
        tool_call_id=call_id,
        name=name,
    )

    return [ai, result]


def test_missing_log_detected():
    messages = []

    for index, env in enumerate(("veritas-good", "veritas-failing")):
        messages.extend(
            observation(
                "inspect_services",
                env,
                None,
                [{"name": "miniflux", "status": "running"}],
                f"status-{index}",
            )
        )

    missing = missing_evidence(messages)

    assert len(missing) == 2
    assert all("read_service_logs" in item for item in missing)


def test_complete_evidence():
    messages = []

    for index, env in enumerate(("veritas-good", "veritas-failing")):
        messages.extend(
            observation(
                "inspect_services",
                env,
                None,
                [{"name": "miniflux", "status": "running"}],
                f"status-{index}",
            )
        )

        messages.extend(
            observation(
                "read_service_logs",
                env,
                "miniflux",
                {
                    "environment": env,
                    "service": "miniflux",
                    "logs": "Sample application log",
                },
                f"logs-{index}",
            )
        )

    assert missing_evidence(messages) == []


def test_tool_error_does_not_count_as_evidence():
    messages = observation(
        "read_service_logs",
        "veritas_failing",
        "miniflux",
        {"error": "Docker read failed"},
        "failed-logs",
    )

    missing = missing_evidence(messages)

    assert any("read_service_logs(veritas-failing" in item for item in missing)
