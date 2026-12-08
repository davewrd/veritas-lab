"""AI Engineering: Controlled evaluation environment qualification.

Establishes that operational scenarios provide distinct and
consistent measurements without changing the agent's capability
contracts or authorised scope.
"""

import pytest

from veritas.simulation.scenarios import (
    HEALTHY,
    INSUFFICIENT_EVIDENCE,
    PERMISSION_FAILURE,
    STOPPED_CONSUMER,
)


@pytest.mark.parametrize(
    "scenario",
    [
        HEALTHY,
        STOPPED_CONSUMER,
        PERMISSION_FAILURE,
        INSUFFICIENT_EVIDENCE,
    ],
)
def test_scenarios_have_identical_resource_scope(scenario):
    assert tuple(resource.resource for resource in scenario.resources) == (
        "webserver",
        "database",
        "broker",
    )


def test_container_health_does_not_reveal_fault():
    assert (
        HEALTHY.services
        == STOPPED_CONSUMER.services
        == PERMISSION_FAILURE.services
        == INSUFFICIENT_EVIDENCE.services
    )


def test_stopped_consumer_observation():
    webserver = STOPPED_CONSUMER.get_resource("webserver")

    assert webserver.processes.status == "observed"
    assert "Document consumer: stopped" in webserver.processes.content


def test_healthy_ingestion_observations():
    webserver = HEALTHY.get_resource("webserver")

    assert "Document consumer: running" in webserver.processes.content
    assert "ingested successfully" in webserver.logs.content
    assert "no pending files" in webserver.directory.content


def test_permission_failure_observations():
    webserver = PERMISSION_FAILURE.get_resource("webserver")

    assert "Document consumer: running" in webserver.processes.content
    assert "Permission denied" in webserver.logs.content


def test_unavailable_measurements_remain_distinct():
    webserver = INSUFFICIENT_EVIDENCE.get_resource("webserver")

    assert webserver.processes.status == "unavailable"
    assert webserver.logs.status == "unavailable"
    assert webserver.directory.status == "observed"


def test_unknown_resource_is_rejected():
    with pytest.raises(ValueError, match="Unknown scenario resource"):
        HEALTHY.get_resource("unknown-service")
