"""AI Engineering: Evaluation capability qualification.

Verifies that different operational scenarios can be supplied
to the same agent harness without changing its capability
contracts or leaking scenario identity through those contracts.
"""

import pytest

from veritas.simulation.paperless import (
    EmptyParameters,
    LogParameters,
    build_paperless_registry,
    build_paperless_scope,
)
from veritas.simulation.scenarios import (
    HEALTHY,
    INSUFFICIENT_EVIDENCE,
    PERMISSION_FAILURE,
    STOPPED_CONSUMER,
)

SCENARIOS = (
    HEALTHY,
    STOPPED_CONSUMER,
    PERMISSION_FAILURE,
    INSUFFICIENT_EVIDENCE,
)

ENVIRONMENT = "paperless-simulated"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_capability_contracts_are_identical(scenario):
    scope = build_paperless_scope()

    baseline = build_paperless_registry(STOPPED_CONSUMER)
    candidate = build_paperless_registry(scenario)

    assert candidate.describe_authorised(scope) == (baseline.describe_authorised(scope))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_registered_capabilities_return_scenario_observations(scenario):
    registry = build_paperless_registry(scenario)

    result = registry.get("discover_services").handler(
        ENVIRONMENT,
        ENVIRONMENT,
        EmptyParameters(),
    )

    assert result == scenario.services

    for resource in scenario.resources:
        processes = registry.get("inspect_processes").handler(
            ENVIRONMENT,
            resource.resource,
            EmptyParameters(),
        )

        logs = registry.get("read_service_logs").handler(
            ENVIRONMENT,
            resource.resource,
            LogParameters(tail=200),
        )

        directory = registry.get("inspect_directory").handler(
            ENVIRONMENT,
            resource.resource,
            EmptyParameters(),
        )

        assert processes == resource.processes
        assert logs == resource.logs
        assert directory == resource.directory


def test_registries_are_isolated():
    healthy = build_paperless_registry(HEALTHY)
    failing = build_paperless_registry(STOPPED_CONSUMER)

    healthy_handler = healthy.get("inspect_processes").handler
    failing_handler = failing.get("inspect_processes").handler

    healthy_before = healthy_handler(
        ENVIRONMENT,
        "webserver",
        EmptyParameters(),
    )

    failing_result = failing_handler(
        ENVIRONMENT,
        "webserver",
        EmptyParameters(),
    )

    healthy_after = healthy_handler(
        ENVIRONMENT,
        "webserver",
        EmptyParameters(),
    )

    assert "Document consumer: running" in healthy_before.content
    assert "Document consumer: stopped" in failing_result.content
    assert healthy_before == healthy_after


@pytest.mark.parametrize("tail", [1, 2, 200])
def test_log_retrieval_respects_requested_tail(tail):
    registry = build_paperless_registry(PERMISSION_FAILURE)

    result = registry.get("read_service_logs").handler(
        ENVIRONMENT,
        "webserver",
        LogParameters(tail=tail),
    )

    original = PERMISSION_FAILURE.get_resource("webserver").logs

    assert result.status == "observed"
    assert result.content.splitlines() == (original.content.splitlines()[-tail:])


def test_unavailable_logs_are_not_truncated():
    registry = build_paperless_registry(INSUFFICIENT_EVIDENCE)

    result = registry.get("read_service_logs").handler(
        ENVIRONMENT,
        "webserver",
        LogParameters(tail=1),
    )

    expected = INSUFFICIENT_EVIDENCE.get_resource("webserver").logs

    assert result.status == "unavailable"
    assert result == expected
