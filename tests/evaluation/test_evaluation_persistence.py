"""Qualification of durable evaluation experiment artifacts."""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_evaluation_runner import _build_model

from veritas.evaluation.campaign import run_campaign
from veritas.evaluation.judge import JudgeVerdict
from veritas.evaluation.lifecycle import EnvironmentVerification
from veritas.evaluation.persistence import (
    EvaluationStore,
    capture_judge_configuration,
    capture_model_configuration,
)
from veritas.evaluation.runner import InvalidExperimentError
from veritas.evaluation.suites.paperless.cases import (
    STOPPED_CONSUMER_CASE,
)


def _start_store(tmp_path):
    store = EvaluationStore(
        root=tmp_path,
        campaign_id="example-campaign",
    )

    store.start_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        trials_per_case=3,
        model_configuration={
            "provider": "openai",
            "model": "example-model",
        },
        source_revision="example-revision",
        max_actions=8,
        max_decisions=12,
        max_repairs=2,
    )

    return store


def test_store_creates_versioned_manifest(tmp_path):
    store = _start_store(tmp_path)

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["schema_version"] == 4
    assert manifest["judge_configuration"] is None
    assert manifest["campaign_id"] == "example-campaign"
    assert manifest["status"] == "running"
    assert manifest["planned_trials"] == 3

    assert manifest["source_revision"] == "example-revision"

    assert manifest["budgets"] == {
        "max_actions": 8,
        "max_decisions": 12,
        "max_repairs": 2,
    }

    assert manifest["cases"][0]["case_id"] == (STOPPED_CONSUMER_CASE.case_id)

    assert manifest["trial_ids"] == []


def test_failed_campaign_is_recorded(tmp_path):
    store = _start_store(tmp_path)

    store.fail_campaign(
        error_type="RuntimeError",
    )

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["status"] == "failed"
    assert manifest["failure"]["error_type"] == "RuntimeError"
    assert manifest["finished_at"]


def test_campaign_directory_cannot_be_overwritten(tmp_path):
    _start_store(tmp_path)

    with pytest.raises(FileExistsError):
        EvaluationStore(
            root=tmp_path,
            campaign_id="example-campaign",
        )


def test_model_configuration_excludes_credentials(monkeypatch):
    monkeypatch.setenv("VERITAS_PROVIDER", "openai")
    monkeypatch.setenv("VERITAS_MODEL", "example-model")
    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "SECRET_CANARY",
    )

    configuration = capture_model_configuration()

    assert configuration == {
        "provider": "openai",
        "model": "example-model",
    }

    assert "SECRET_CANARY" not in json.dumps(configuration)


def test_capture_default_judge_configuration(monkeypatch):
    monkeypatch.delenv(
        "VERITAS_JUDGE_PROVIDER",
        raising=False,
    )

    monkeypatch.delenv(
        "VERITAS_JUDGE_MODEL",
        raising=False,
    )

    assert capture_judge_configuration() == {
        "provider": "openai",
        "model": "gpt-5.1",
    }


def test_capture_explicit_judge_configuration(monkeypatch):
    monkeypatch.setenv(
        "VERITAS_JUDGE_PROVIDER",
        "ollama",
    )

    monkeypatch.setenv(
        "VERITAS_JUDGE_MODEL",
        "judge-model",
    )

    assert capture_judge_configuration() == {
        "provider": "ollama",
        "model": "judge-model",
    }


def test_store_persists_trial_evaluation_results(tmp_path):
    store = _start_store(tmp_path)

    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status="pass",
        rationale="Correct diagnosis.",
    )

    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        judge=judge,
        campaign_id=store.campaign_id,
    )

    trial = campaign.trials[0]

    store.save_trial(trial)

    path = store.trials_directory / f"{trial.trial_id}.json"

    payload = json.loads(path.read_text())

    assert payload["schema_version"] == 4
    assert payload["trial_id"] == trial.trial_id
    assert payload["campaign_id"] == store.campaign_id

    assert payload["duration_seconds"] == trial.duration_seconds

    assert payload["evaluation_duration_seconds"] == (trial.evaluation_duration_seconds)

    grades = {grade["dimension"]: grade for grade in payload["evaluation"]["grades"]}

    assert grades["diagnostic_correctness"]["status"] == "pass"

    assert grades["diagnostic_correctness"]["rationale"] == ("Correct diagnosis.")

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["trial_ids"] == [trial.trial_id]


def test_store_persists_completed_campaign_summary(tmp_path):
    store = _start_store(tmp_path)

    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        trials_per_case=3,
        campaign_id=store.campaign_id,
        observer=store.save_trial,
    )

    store.finish_campaign(campaign)

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["status"] == "completed"
    assert manifest["finished_at"]
    assert manifest["summary"]["total_trials"] == 3

    assert manifest["summary"]["mean_investigation_duration_seconds"] == (
        campaign.mean_investigation_duration_seconds
    )

    assert manifest["summary"]["mean_evaluation_duration_seconds"] == (
        campaign.mean_evaluation_duration_seconds
    )

    assert manifest["summary"]["duration_seconds"] == (campaign.duration_seconds)

    assert manifest["trial_ids"] == [trial.trial_id for trial in campaign.trials]


def test_store_persists_judge_configuration(tmp_path):
    store = EvaluationStore(
        root=tmp_path,
        campaign_id="judge-configuration-test",
    )

    store.start_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        trials_per_case=1,
        model_configuration={
            "provider": "ollama",
            "model": "investigator-model",
        },
        judge_configuration={
            "provider": "openai",
            "model": "judge-model",
        },
        source_revision="test-revision",
        max_actions=8,
        max_decisions=12,
        max_repairs=2,
    )

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["judge_configuration"] == {
        "provider": "openai",
        "model": "judge-model",
    }

    assert manifest["model_configuration"] == {
        "provider": "ollama",
        "model": "investigator-model",
    }


def test_store_persists_experimental_verification(tmp_path):
    store = _start_store(tmp_path)

    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        campaign_id=store.campaign_id,
    )

    trial = replace(
        campaign.trials[0],
        verification=EnvironmentVerification(
            valid=True,
            rationale="Consumer absence independently verified.",
        ),
    )

    store.save_trial(trial)

    path = store.trials_directory / f"{trial.trial_id}.json"

    payload = json.loads(path.read_text())

    assert payload["verification"] == {
        "valid": True,
        "rationale": "Consumer absence independently verified.",
        "measurements": {},
        "resource_identities": {},
    }


def test_campaign_persists_experimental_attempt(tmp_path):
    store = _start_store(tmp_path)

    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        observer=store.save_trial,
        attempt_observer=store.save_attempt,
        campaign_id=store.campaign_id,
    )

    trial = campaign.trials[0]

    path = store.attempts_directory / f"{trial.trial_id}.json"

    payload = json.loads(path.read_text())

    assert payload["trial_id"] == trial.trial_id
    assert payload["investigation_completed"] is True
    assert payload["error_type"] is None
    assert payload["cleanup_error_type"] is None

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["attempt_ids"] == [trial.trial_id]
    assert manifest["trial_ids"] == [trial.trial_id]


def test_invalid_experiment_is_persisted(tmp_path):
    store = _start_store(tmp_path)

    lifecycle = Mock()

    lifecycle.verify.return_value = EnvironmentVerification(
        valid=False,
        rationale="Unexpected operational conditions.",
    )

    case = replace(
        STOPPED_CONSUMER_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    with pytest.raises(InvalidExperimentError):
        run_campaign(
            suite="paperless",
            cases=(case,),
            model_factory=_build_model,
            observer=store.save_trial,
            attempt_observer=store.save_attempt,
            campaign_id=store.campaign_id,
        )

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert len(manifest["attempt_ids"]) == 1
    assert manifest["trial_ids"] == []

    attempt_id = manifest["attempt_ids"][0]

    path = store.attempts_directory / f"{attempt_id}.json"

    payload = json.loads(path.read_text())

    assert payload["investigation_completed"] is False
    assert payload["verification"]["valid"] is False
    assert payload["error_type"] == "InvalidExperimentError"
    assert payload["cleanup_error_type"] is None

    lifecycle.reset.assert_called_once()


def test_invalid_experiment_with_cleanup_failure_is_persisted(tmp_path):
    store = _start_store(tmp_path)

    lifecycle = Mock()

    lifecycle.verify.return_value = EnvironmentVerification(
        valid=False,
        rationale="Unexpected operational conditions.",
    )

    lifecycle.reset.side_effect = OSError("Cleanup failed")

    case = replace(
        STOPPED_CONSUMER_CASE,
        lifecycle_factory=lambda: lifecycle,
    )

    with pytest.raises(ExceptionGroup) as exc:
        run_campaign(
            suite="paperless",
            cases=(case,),
            model_factory=_build_model,
            observer=store.save_trial,
            attempt_observer=store.save_attempt,
            campaign_id=store.campaign_id,
        )

    errors = exc.value.exceptions

    assert len(errors) == 2
    assert isinstance(errors[0], InvalidExperimentError)
    assert isinstance(errors[1], OSError)

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert len(manifest["attempt_ids"]) == 1
    assert manifest["trial_ids"] == []

    attempt_id = manifest["attempt_ids"][0]

    path = store.attempts_directory / f"{attempt_id}.json"

    payload = json.loads(path.read_text())

    assert payload["investigation_completed"] is False
    assert payload["error_type"] == "InvalidExperimentError"
    assert payload["cleanup_error_type"] == "OSError"
    assert "interrupted_trial" not in payload

    lifecycle.reset.assert_called_once()
