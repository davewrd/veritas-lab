"""Qualify process evidence independently of model decisions and ingestion."""

import json
import os
from unittest.mock import Mock

import pytest

from veritas.adapters.docker.collector import DockerCollector
from veritas.domain.decision import ObserveAction
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.evaluation.contracts import EvidenceMeasurement, EvidenceRequirement
from veritas.evaluation.graders.evidence_acquisition import grade_evidence_acquisition
from veritas.lab.paperless.environment import (
    PROJECT,
    build_paperless_docker_environment,
)
from veritas.runtime.admission import DecisionAdmission
from veritas.runtime.executor import CapabilityExecutor


def _inspect_webserver():
    registry, scope = build_paperless_docker_environment()
    executor = CapabilityExecutor(DecisionAdmission(registry))
    state = InvestigationState(
        request=InvestigationRequest("Check document ingestion.", scope),
        budget=InvestigationBudget(max_actions=2),
    )
    requirement = EvidenceRequirement(
        description="Inspect webserver processes.",
        alternatives=(
            EvidenceMeasurement(
                capability="inspect_services",
                target="webserver",
                required_parameters={"aspects": ["processes"]},
            ),
        ),
    )
    for aspects in (["state"], ["state", "processes"]):
        action = ObserveAction(
            kind="observe",
            capability="inspect_services",
            target="webserver",
            parameters={"aspects": aspects},
            question_to_resolve="What is running in the webserver?",
            evidence_refs=[],
        )
        state = executor.execute_observation(state, action)
        record = state.evidence[-1]
        grade = grade_evidence_acquisition(
            investigation=state, requirements=(requirement,)
        )
        assert record.parameters == {"aspects": aspects}
        if "processes" not in aspects or record.status != "observed":
            assert grade.status == "fail"
            assert grade.evidence_refs == ()
        else:
            assert grade.status == "pass"
            assert grade.evidence_refs == (record.evidence_id,)
        if "processes" not in aspects:
            assert record.status == "observed", record.content
    return record


def _consumer_count(record):
    assert record.status == "observed", record.content
    observations = json.loads(record.content)["observations"]
    return observations["process_signature_matches"]["paperless_document_consumer"]


@pytest.mark.parametrize(
    "running", [True, False, None], ids=["running", "disabled", "header-only"]
)
def test_consumer_evidence_through_runtime(monkeypatch, running):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr("pathlib.Path.is_socket", lambda path: True)
    identity = json.dumps(
        {
            "id": "b" * 64,
            "project": PROJECT,
            "service": "webserver",
            "image": "paperless",
            "status": "running",
            "health": "healthy",
        }
    )
    args = "PID COMMAND\n1 python other.py document_consumer"
    if running is None:
        args = "PID COMMAND"
    elif running:
        args += "\n2 python3 manage.py document_consumer"
    # Only the Docker CLI boundary is simulated.
    run = Mock(
        side_effect=[
            "",
            "b" * 64,
            identity,
            identity,
            identity,
            "PID PPID COMMAND\n1 0 python",
            args,
        ]
    )
    monkeypatch.setattr(DockerCollector, "_run", run)
    record = _inspect_webserver()
    if running is None:
        assert record.status == "unavailable"
        assert record.content == "Invalid Docker process listing"
    else:
        assert _consumer_count(record) == int(running)
    run.assert_called_with("container", "top", "b" * 64, "-eo", "pid,args")


def test_live_consumer_measurement():
    expected = os.getenv("VERITAS_EXPECT_CONSUMER")
    if expected is None:
        pytest.skip(
            "Set VERITAS_EXPECT_CONSUMER to running or disabled for the local lab"
        )
    assert expected in {"running", "disabled"}
    count = _consumer_count(_inspect_webserver())
    print(f"Document consumer matches: {count}")
    assert (count > 0) == (expected == "running")
