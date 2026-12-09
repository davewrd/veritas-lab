"""Qualification of durable evaluation experiment artifacts."""

import json

import pytest

from veritas.evaluation.persistence import (
    EvaluationStore,
    capture_model_configuration,
)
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

    assert manifest["schema_version"] == 1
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
