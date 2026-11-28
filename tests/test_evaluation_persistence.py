import json
from dataclasses import replace

from langchain_core.messages import AIMessage, ToolMessage

from veritas.application.investigate import InvestigationOutcome
from veritas.evaluation.grader import (
    EvaluationCheck,
    EvaluationGrade,
)
from veritas.evaluation.persistence import (
    persist_evaluation,
    persist_evaluation_failure,
    scenario_fingerprint,
)
from veritas.evaluation.runner import EvaluationTrial
from veritas.evaluation.scenarios import (
    CREDENTIAL_MISMATCH,
    HEALTHY,
)


def make_trial() -> EvaluationTrial:
    return EvaluationTrial(
        scenario_id=HEALTHY.scenario_id,
        duration_seconds=1.25,
        outcome=InvestigationOutcome(
            messages=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "inspect_services",
                            "args": {
                                "environment": "veritas-good",
                            },
                            "id": "call-1",
                            "type": "tool_call",
                        }
                    ],
                ),
                ToolMessage(
                    content="[]",
                    name="inspect_services",
                    tool_call_id="call-1",
                ),
            ],
            missing_evidence=["target application logs"],
            proposal_recorded=False,
            requested_additional_evidence=False,
            requested_proposal=False,
            authentication={},
            authentication_ready=False,
        ),
        grade=EvaluationGrade(
            checks=(
                EvaluationCheck(
                    name="evidence_completeness",
                    status="failed",
                    reason="Missing application logs",
                ),
            )
        ),
    )


def test_scenario_fingerprint_is_stable():
    assert scenario_fingerprint(HEALTHY) == (scenario_fingerprint(HEALTHY))


def test_scenario_fingerprint_changes_with_observations():
    modified = replace(
        HEALTHY,
        target=replace(
            HEALTHY.target,
            application_logs="Different application logs",
        ),
    )

    assert scenario_fingerprint(HEALTHY) != (scenario_fingerprint(modified))


def test_different_scenarios_have_different_fingerprints():
    assert scenario_fingerprint(HEALTHY) != (scenario_fingerprint(CREDENTIAL_MISMATCH))


def test_persist_evaluation_records_grade_and_tool_exchanges(
    tmp_path,
):
    path = persist_evaluation(
        scenario=HEALTHY,
        trial=make_trial(),
        directory=tmp_path,
    )

    record = json.loads(path.read_text(encoding="utf-8"))

    assert path.exists()
    assert record["schema_version"] == 1
    assert record["scenario_id"] == "healthy"
    assert record["duration_seconds"] == 1.25
    assert record["grade"]["passed"] is False

    assert record["observations"]["missing_evidence"] == [
        "target application logs",
    ]

    exchanges = record["tool_exchanges"]

    assert len(exchanges) == 2
    assert exchanges[0]["type"] == "tool_call"
    assert exchanges[1]["type"] == "tool_result"
    assert exchanges[0]["id"] == exchanges[1]["id"]

    assert not list(tmp_path.glob("*.tmp"))


def test_evaluation_trials_are_persisted_separately(
    tmp_path,
):
    first = persist_evaluation(
        scenario=HEALTHY,
        trial=make_trial(),
        directory=tmp_path,
    )

    second = persist_evaluation(
        scenario=HEALTHY,
        trial=make_trial(),
        directory=tmp_path,
    )

    assert first != second
    assert first.exists()
    assert second.exists()


def test_persist_evaluation_failure(tmp_path):
    path = persist_evaluation_failure(
        scenario=HEALTHY,
        duration_seconds=12.5,
        error=TimeoutError("Synthetic timeout"),
        directory=tmp_path,
    )

    record = json.loads(path.read_text(encoding="utf-8"))

    assert record["schema_version"] == 1
    assert record["scenario_id"] == "healthy"
    assert record["status"] == "execution_error"
    assert record["duration_seconds"] == 12.5

    assert record["error"] == {
        "type": "TimeoutError",
    }

    assert record["grade"] is None
    assert record["observations"] is None
    assert record["tool_exchanges"] is None

    assert not list(tmp_path.glob("*.tmp"))


def test_failure_record_does_not_disclose_exception_message(
    tmp_path,
):
    path = persist_evaluation_failure(
        scenario=HEALTHY,
        duration_seconds=1.0,
        error=RuntimeError("synthetic-sensitive-value"),
        directory=tmp_path,
    )

    content = path.read_text(encoding="utf-8")

    assert "synthetic-sensitive-value" not in content


def test_persist_interrupted_evaluation(tmp_path):
    path = persist_evaluation_failure(
        scenario=HEALTHY,
        duration_seconds=2.0,
        error=KeyboardInterrupt(),
        directory=tmp_path,
    )

    record = json.loads(path.read_text(encoding="utf-8"))

    assert record["status"] == "interrupted"
    assert record["grade"] is None
