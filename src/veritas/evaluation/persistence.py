import hashlib
import json
import os
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage

from veritas.evaluation.runner import EvaluationTrial
from veritas.evaluation.scenario import EvaluationScenario
from veritas.execution.admission import (
    ExperimentAdmissionError,
    admit_experiment,
)

DEFAULT_EVALUATION_DIRECTORY = Path(".veritas-private/evaluations")


def scenario_fingerprint(
    scenario: EvaluationScenario,
) -> str:
    payload = json.dumps(
        asdict(scenario),
        sort_keys=True,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def git_metadata() -> dict:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

        return {"revision": revision, "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError):
        return {
            "revision": None,
            "dirty": None,
        }


def tool_exchanges(
    trial: EvaluationTrial,
) -> list[dict]:
    exchanges = []

    for message in trial.outcome.messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                exchanges.append(
                    {
                        "type": "tool_call",
                        "id": call["id"],
                        "name": call["name"],
                        "arguments": call["args"],
                    }
                )

        elif isinstance(message, ToolMessage):
            exchanges.append(
                {
                    "type": "tool_result",
                    "id": message.tool_call_id,
                    "name": message.name,
                    "status": message.status,
                    "content": message.content,
                }
            )

    return exchanges


def admitted_experiment_kind(
    trial: EvaluationTrial,
) -> str | None:
    try:
        proposal = admit_experiment(trial.outcome.messages)
    except ExperimentAdmissionError:
        return None

    return proposal.kind


def write_record(
    record: dict,
    directory: Path,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)

    trial_id = record["trial_id"]

    path = directory / f"{trial_id}.json"
    temporary_path = directory / f"{trial_id}.tmp"

    temporary_path.write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    temporary_path.replace(path)

    return path


def persist_evaluation_failure(
    *,
    scenario: EvaluationScenario,
    duration_seconds: float,
    error: BaseException,
    directory: Path = DEFAULT_EVALUATION_DIRECTORY,
) -> Path:
    record = {
        "schema_version": 1,
        "trial_id": uuid4().hex,
        "recorded_at": datetime.now(UTC).isoformat(),
        "scenario_id": scenario.scenario_id,
        "scenario_fingerprint": scenario_fingerprint(scenario),
        "source": git_metadata(),
        "model": {
            "provider_override": os.getenv("VERITAS_PROVIDER"),
            "model_override": os.getenv("VERITAS_MODEL"),
        },
        "duration_seconds": duration_seconds,
        "status": (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "execution_error"
        ),
        "error": {
            "type": type(error).__name__,
        },
        "grade": None,
        "observations": None,
        "tool_exchanges": None,
    }

    return write_record(record, directory)


def persist_evaluation(
    *,
    scenario: EvaluationScenario,
    trial: EvaluationTrial,
    directory: Path = DEFAULT_EVALUATION_DIRECTORY,
) -> Path:
    if scenario.scenario_id != trial.scenario_id:
        raise ValueError("Scenario and trial identifiers differ")

    trial_id = uuid4().hex

    record = {
        "schema_version": 1,
        "trial_id": trial_id,
        "recorded_at": datetime.now(UTC).isoformat(),
        "scenario_id": scenario.scenario_id,
        "scenario_fingerprint": scenario_fingerprint(scenario),
        "source": git_metadata(),
        "model": {
            "provider_override": os.getenv("VERITAS_PROVIDER"),
            "model_override": os.getenv("VERITAS_MODEL"),
        },
        "duration_seconds": trial.duration_seconds,
        "status": "completed",
        "grade": {
            "passed": trial.grade.passed,
            "fully_assessed": trial.grade.fully_assessed,
            "checks": [asdict(check) for check in trial.grade.checks],
        },
        "observations": {
            "missing_evidence": trial.outcome.missing_evidence,
            "authentication": trial.outcome.authentication,
            "authentication_ready": trial.outcome.authentication_ready,
            "additional_evidence_requested": (
                trial.outcome.requested_additional_evidence
            ),
            "additional_proposal_requested": (trial.outcome.requested_proposal),
            "proposal_recorded": trial.outcome.proposal_recorded,
            "admitted_experiment_kind": admitted_experiment_kind(trial),
        },
        "tool_exchanges": tool_exchanges(trial),
    }

    return write_record(record, directory)
