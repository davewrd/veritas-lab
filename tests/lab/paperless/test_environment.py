from unittest.mock import Mock

import pytest

from veritas.adapters.docker.collector import DockerCollector, DockerServiceBinding
from veritas.domain.decision import ObserveAction
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.lab.paperless import environment
from veritas.runtime.admission import AdmissionError, DecisionAdmission
from veritas.runtime.executor import CapabilityExecutor


def test_lab_binds_expected_services_and_checks_intake_mount(monkeypatch, tmp_path):
    intake = tmp_path / ".veritas-private/labs/paperless-dev/consume"
    (intake / "nested").mkdir(parents=True)
    (intake / "nested/probe.txt").touch()
    (intake / "link").symlink_to(intake / "nested", target_is_directory=True)
    monkeypatch.chdir(tmp_path)

    broker = DockerServiceBinding("broker", environment.PROJECT, "a" * 64, "broker")
    webserver = DockerServiceBinding(
        "webserver", environment.PROJECT, "b" * 64, "paperless"
    )
    collector = Mock()
    collector.bind_service.side_effect = (broker, webserver)
    monkeypatch.setattr(environment, "DockerCollector", Mock(return_value=collector))

    registry, scope = environment.build_paperless_docker_environment()
    executor = CapabilityExecutor(DecisionAdmission(registry))
    state = InvestigationState(
        request=InvestigationRequest("Check document ingestion.", scope),
        budget=InvestigationBudget(max_actions=2),
    )
    action = ObserveAction(
        kind="observe",
        capability="inspect_directory",
        target="webserver",
        question_to_resolve="Are there files waiting in intake?",
        evidence_refs=[],
    )
    with pytest.raises(AdmissionError):
        executor.execute_observation(
            state, action.model_copy(update={"target": "../unbound"})
        )
    collector.verify_bind_mount.assert_not_called()

    updated = executor.execute_observation(state, action)

    collector.verify_bind_mount.assert_called_once_with(
        binding=webserver, source=intake, destination=environment.INTAKE_MOUNT
    )
    assert updated.evidence[0].status == "observed"
    assert '"regular_files": 1' in updated.evidence[0].content


@pytest.mark.parametrize("consumer_running", [False, True])
def test_process_measurement_counts_consumer_without_returning_arguments(
    monkeypatch, tmp_path, consumer_running
):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr("pathlib.Path.is_socket", lambda path: True)
    collector = DockerCollector(socket_path=tmp_path / "docker.sock")
    binding = DockerServiceBinding(
        "webserver", environment.PROJECT, "b" * 64, "paperless"
    )
    monkeypatch.setattr(collector, "_inspect_identity", Mock(return_value={}))
    processes = "PID COMMAND\n1 python other.py document_consumer PRIVATE_ARGUMENT"
    if consumer_running:
        processes += "\n2 /usr/bin/python3 /app/manage.py document_consumer"
    monkeypatch.setattr(
        collector, "_run", Mock(side_effect=("PID PPID COMMAND\n1 0 python", processes))
    )

    observations = collector.inspect_service(
        binding=binding,
        include_state=False,
        include_processes=True,
        process_signatures={
            "paperless_document_consumer": environment.CONSUMER_SIGNATURE
        },
    )

    assert observations["process_signature_matches"] == {
        "paperless_document_consumer": int(consumer_running),
    }
    assert "PRIVATE_ARGUMENT" not in str(observations)
