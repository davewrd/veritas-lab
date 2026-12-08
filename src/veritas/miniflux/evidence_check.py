import json

from langchain_core.messages import AIMessage, ToolMessage

ENVIRONMENTS = ("veritas-good", "veritas-failing")


def missing_evidence(messages: list) -> list[str]:
    """Identify required Miniflux observations not successfully collected."""

    required = {("inspect_services", env, None) for env in ENVIRONMENTS} | {
        ("read_service_logs", env, "miniflux") for env in ENVIRONMENTS
    }

    calls = {}
    observed = set()

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = call

        if not isinstance(message, ToolMessage):
            continue

        call = calls.get(message.tool_call_id)
        if call is None or message.status == "error":
            continue

        try:
            payload = json.loads(message.content)
        except (TypeError, ValueError):
            continue

        if isinstance(payload, dict) and "error" in payload:
            continue

        if not payload:
            continue

        name = call["name"]
        arguments = call["args"]
        environment = arguments.get("environment")

        if name == "inspect_services":
            if isinstance(payload, list):
                observed.add((name, environment, None))

        elif name == "read_service_logs":
            service = arguments.get("service")
            if (
                isinstance(payload, dict)
                and payload.get("environment") == environment
                and payload.get("service") == service
                and isinstance(payload.get("logs"), str)
                and payload["logs"].strip()
            ):
                observed.add((name, environment, service))

    missing = required - observed

    return [
        f"{name}({environment}, {service})" if service else f"{name}({environment})"
        for name, environment, service in sorted(missing)
    ]


def authentication_observations(messages: list) -> dict[str, str]:
    """Classify live database authentication observations by environment."""

    calls = {}
    observations = {env: "missing" for env in ENVIRONMENTS}

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = call

        elif isinstance(message, ToolMessage):
            call = calls.get(message.tool_call_id)

            if call is None:
                continue

            if call["name"] != "check_database_authentication":
                continue

            environment = call["args"].get("environment")

            if environment not in ENVIRONMENTS:
                continue

            # A failed or malformed invocation cannot establish authentication.
            observations[environment] = "indeterminate"

            if message.status == "error":
                continue

            try:
                payload = json.loads(message.content)
            except (TypeError, ValueError):
                continue

            if not isinstance(payload, dict):
                continue

            if payload.get("environment") != environment:
                continue

            if payload.get("check") != "configured_database_authentication":
                continue

            status = payload.get("result")

            if status in ("authenticated", "authentication_rejected"):
                observations[environment] = status

    return observations


def authentication_contrast_ready(observations: dict[str, str]) -> bool:
    """Require a live successful baseline and a rejected target."""

    return (
        observations.get("veritas-good") == "authenticated"
        and observations.get("veritas-failing") == "authentication_rejected"
    )


def has_experiment_proposal(messages: list) -> bool:
    """Check whether a validated experiment proposal was recorded."""
    calls = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                calls[call["id"]] = call

        elif isinstance(message, ToolMessage):
            call = calls.get(message.tool_call_id)

            if (
                call is None
                or call["name"] != "propose_experiment"
                or message.status == "error"
            ):
                continue

            try:
                payload = json.loads(message.content)
            except (TypeError, ValueError):
                continue

            if (
                isinstance(payload, dict)
                and payload.get("status") == "proposed"
                and payload.get("execution") == "not_performed"
                and isinstance(payload.get("experiment"), dict)
            ):
                return True

    return False
