"""AI Engineering: Evaluation experiment tracking.

Preserves observed agent behaviour, grading outcomes and
experiment configuration for retrospective analysis.

Serialises explicit evaluation artifacts rather than live
graph objects, model clients or executable capabilities.
"""

import json
import os
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from veritas.evaluation.campaign import EvaluationCampaign
from veritas.evaluation.contracts import EvaluationCase
from veritas.evaluation.results import EVALUATION_DIMENSIONS
from veritas.evaluation.runner import EvaluationAttempt, EvaluationTrial

SCHEMA_VERSION = 4


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def capture_source_revision() -> str | None:
    """Capture the current Git revision when available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    return result.stdout.strip() or None


def capture_model_configuration() -> dict[str, str]:
    """Capture configured model selection without credentials."""

    provider = os.getenv("VERITAS_PROVIDER", "openai")

    default_model = "qwen3:8b" if provider == "ollama" else "gpt-5.1"

    return {
        "provider": provider,
        "model": os.getenv("VERITAS_MODEL") or default_model,
    }


def capture_judge_configuration() -> dict[str, str]:
    """Capture configured evaluator selection without credentials."""

    provider = os.getenv("VERITAS_JUDGE_PROVIDER", "openai")

    default_model = "qwen3:8b" if provider == "ollama" else "gpt-5.1"

    return {
        "provider": provider,
        "model": os.getenv("VERITAS_JUDGE_MODEL") or default_model,
    }


def serialise_trial(
    trial: EvaluationTrial,
) -> dict:
    """Create an explicit persistent trial representation."""

    result = trial.result

    model_failure = result.get("model_failure")

    decision = result["decision"]
    feedback = result["feedback"]

    terminal_outcome_accepted = result["terminal_outcome_accepted"]

    retained_proposal = (
        decision.model_dump(mode="json") if decision is not None else None
    )

    accepted_outcome = None

    if terminal_outcome_accepted:
        if decision is None or decision.action.kind not in (
            "conclude",
            "stop",
            "request_capability",
        ):
            raise ValueError("Invalid accepted terminal outcome")

        accepted_outcome = decision.action.model_dump(mode="json")

    return {
        "schema_version": SCHEMA_VERSION,
        "trial_id": trial.trial_id,
        "case_id": trial.case_id,
        "case_version": trial.case_version,
        "recorded_at": _utc_now(),
        "duration_seconds": trial.duration_seconds,
        "evaluation_duration_seconds": trial.evaluation_duration_seconds,
        "verification": (
            asdict(trial.verification) if trial.verification is not None else None
        ),
        "investigation": asdict(result["investigation"]),
        "execution": {
            "decisions_used": result["decisions_used"],
            "max_decisions": result["max_decisions"],
            "repairs_used": result["repairs_used"],
            "max_repairs": result["max_repairs"],
            "rejected_decisions": sum(
                event.kind == "decision_rejected" for event in trial.events
            ),
            "model_failure": (
                asdict(model_failure) if model_failure is not None else None
            ),
        },
        "retained_proposal": retained_proposal,
        "accepted_outcome": accepted_outcome,
        "terminal_outcome_accepted": terminal_outcome_accepted,
        "final_feedback": (asdict(feedback) if feedback is not None else None),
        "assessment": result["assessment"],
        "stop_reason": result["stop_reason"],
        "trajectory": [asdict(event) for event in trial.events],
        "evaluation": {
            "complete": trial.report.complete,
            "passed": trial.report.passed,
            "grades": [asdict(grade) for grade in trial.report.grades],
        },
    }


def _write_json(
    path: Path,
    payload: dict,
) -> None:
    """Replace a JSON artifact atomically."""

    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")

    try:
        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(path)

    finally:
        temporary.unlink(missing_ok=True)


class EvaluationStore:
    """Persist one evaluation campaign and its trial artifacts."""

    def __init__(
        self,
        *,
        root: Path,
        campaign_id: str,
    ) -> None:
        self.campaign_id = campaign_id
        self.directory = root / campaign_id
        self.trials_directory = self.directory / "trials"
        self.attempts_directory = self.directory / "attempts"

        self.directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.trials_directory.mkdir()
        self.attempts_directory.mkdir()

        self._manifest: dict | None = None

    def start_campaign(
        self,
        *,
        suite: str,
        cases: tuple[EvaluationCase, ...],
        trials_per_case: int,
        model_configuration: dict[str, str],
        source_revision: str | None,
        max_actions: int,
        max_decisions: int,
        max_repairs: int,
        judge_configuration: dict[str, str] | None = None,
    ) -> None:
        self._manifest = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.campaign_id,
            "suite": suite,
            "status": "running",
            "started_at": _utc_now(),
            "source_revision": source_revision,
            "model_configuration": model_configuration,
            "judge_configuration": judge_configuration,
            "trials_per_case": trials_per_case,
            "planned_trials": len(cases) * trials_per_case,
            "budgets": {
                "max_actions": max_actions,
                "max_decisions": max_decisions,
                "max_repairs": max_repairs,
            },
            "cases": [
                {
                    "case_id": case.case_id,
                    "version": case.version,
                    "question": case.question,
                    "expectations": asdict(case.expectations),
                }
                for case in cases
            ],
            "trial_ids": [],
            "attempt_ids": [],
        }

        self._persist_manifest()

    def save_attempt(
        self,
        attempt: EvaluationAttempt,
    ) -> None:
        """Persist an experimental attempt independently of qualification."""

        manifest = self._require_manifest()

        path = self.attempts_directory / f"{attempt.trial_id}.json"

        if path.exists():
            raise ValueError(f"Attempt already persisted: {attempt.trial_id}")

        payload = {
            "schema_version": SCHEMA_VERSION,
            "campaign_id": self.campaign_id,
            "trial_id": attempt.trial_id,
            "case_id": attempt.case_id,
            "case_version": attempt.case_version,
            "recorded_at": _utc_now(),
            "verification": (
                asdict(attempt.verification)
                if attempt.verification is not None
                else None
            ),
            "investigation_completed": attempt.trial is not None,
            "error_type": attempt.error_type,
            "cleanup_error_type": attempt.cleanup_error_type,
        }

        if attempt.trial is not None and (
            attempt.error_type is not None or attempt.cleanup_error_type is not None
        ):
            payload["interrupted_trial"] = serialise_trial(attempt.trial)

        _write_json(path, payload)

        manifest["attempt_ids"].append(attempt.trial_id)

        self._persist_manifest()

    def save_trial(
        self,
        trial: EvaluationTrial,
    ) -> None:
        manifest = self._require_manifest()

        path = self.trials_directory / f"{trial.trial_id}.json"

        if path.exists():
            raise ValueError(f"Trial already persisted: {trial.trial_id}")

        payload = serialise_trial(trial)

        payload["campaign_id"] = self.campaign_id

        _write_json(path, payload)

        manifest["trial_ids"].append(trial.trial_id)

        self._persist_manifest()

    def finish_campaign(
        self,
        campaign: EvaluationCampaign,
    ) -> None:
        manifest = self._require_manifest()

        if campaign.campaign_id != self.campaign_id:
            raise ValueError("Campaign identity mismatch")

        manifest["status"] = "completed"
        manifest["finished_at"] = _utc_now()

        manifest["summary"] = {
            "total_trials": campaign.total_trials,
            "complete_trials": campaign.complete_trials,
            "passed_trials": campaign.passed_trials,
            "qualification_rate": campaign.qualification_rate,
            "mean_decisions": campaign.mean_decisions,
            "mean_observations": campaign.mean_observations,
            "mean_investigation_duration_seconds": (
                campaign.mean_investigation_duration_seconds
            ),
            "mean_evaluation_duration_seconds": (
                campaign.mean_evaluation_duration_seconds
            ),
            "duration_seconds": campaign.duration_seconds,
            "dimensions": {
                dimension: asdict(campaign.summarise_dimension(dimension))
                for dimension in EVALUATION_DIMENSIONS
            },
        }

        self._persist_manifest()

    def fail_campaign(
        self,
        *,
        error_type: str,
    ) -> None:
        manifest = self._require_manifest()

        manifest["status"] = "failed"
        manifest["finished_at"] = _utc_now()
        manifest["failure"] = {
            "error_type": error_type,
        }

        self._persist_manifest()

    def _require_manifest(self) -> dict:
        if self._manifest is None:
            raise RuntimeError("Campaign has not been initialised")

        return self._manifest

    def _persist_manifest(self) -> None:
        _write_json(
            self.directory / "campaign.json",
            self._require_manifest(),
        )
