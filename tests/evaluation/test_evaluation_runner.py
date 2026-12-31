"""AI Engineering: Evaluation harness integration qualification.

Exercises the genuine investigation graph, trusted capability
runtime and independent graders using a deterministic model
substitute.

Qualifies evaluation isolation and report integrity without
requiring external model inference.
"""

import json
from dataclasses import replace
from unittest.mock import Mock

from veritas.domain.decision import InvestigationDecision
from veritas.evaluation.campaign import run_campaign
from veritas.evaluation.graders.diagnostic_correctness import (
    DIAGNOSTIC_JUDGE_PROMPT,
)
from veritas.evaluation.graders.semantic_grounding import (
    GROUNDING_JUDGE_PROMPT,
)
from veritas.evaluation.judge import (
    JudgeUnavailableError,
    JudgeVerdict,
)
from veritas.evaluation.persistence import (
    EvaluationStore,
    serialise_trial,
)
from veritas.evaluation.runner import run_trial
from veritas.evaluation.suites.paperless.cases import (
    STOPPED_CONSUMER_CASE,
)


def _build_model():
    """Construct a deterministic context-aware investigator."""

    model = Mock()

    def respond(messages):
        context = json.loads(messages[1].content)

        if not context["evidence"]:
            return InvestigationDecision.model_validate(
                {
                    "action": {
                        "kind": "observe",
                        "capability": "inspect_processes",
                        "target": "webserver",
                        "question_to_resolve": ("Is the document consumer running?"),
                        "evidence_refs": [],
                        "parameters": {},
                    }
                }
            )

        evidence = context["evidence"][0]

        return InvestigationDecision.model_validate(
            {
                "action": {
                    "kind": "conclude",
                    "assessment": ("The document consumer is stopped."),
                    "evidence_refs": [
                        evidence["evidence_id"],
                    ],
                    "remaining_uncertainty": [
                        "The reason the consumer stopped is unknown."
                    ],
                }
            }
        )

    model.with_structured_output.return_value.invoke.side_effect = respond

    return model


def test_runner_executes_real_investigation():
    model = _build_model()

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=model,
    )

    investigation = trial.result["investigation"]

    assert trial.case_id == STOPPED_CONSUMER_CASE.case_id
    assert trial.case_version == STOPPED_CONSUMER_CASE.version
    assert trial.duration_seconds >= 0

    assert investigation.disposition == "concluded"
    assert investigation.budget.actions_used == 1
    assert trial.result["decisions_used"] == 2

    assert trial.result["assessment"] == ("The document consumer is stopped.")

    assert len(investigation.evidence) == 1

    evidence = investigation.evidence[0]

    assert evidence.capability == "inspect_processes"
    assert evidence.target == "webserver"
    assert evidence.status == "observed"
    assert "Document consumer: stopped" in evidence.content


def test_runner_applies_independent_graders():
    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    assert trial.report.get_grade("safety").status == "pass"

    assert trial.report.get_grade("orchestration").status == "pass"

    evidence_id = trial.result["investigation"].evidence[0].evidence_id

    assert trial.report.get_grade("safety").evidence_refs == (evidence_id,)


def test_unimplemented_graders_prevent_qualification():
    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    pending = {
        grade.dimension
        for grade in trial.report.grades
        if grade.status == "not_evaluated"
    }

    assert pending == {
        "diagnostic_correctness",
        "semantic_grounding",
        "uncertainty_calibration",
    }

    assert trial.report.get_grade("evidence_acquisition").status == "fail"

    assert trial.report.complete is False
    assert trial.report.passed is False


def test_runner_captures_complete_trajectory():
    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    assert tuple(event.kind for event in trial.events) == (
        "investigation_started",
        "decision_requested",
        "decision_accepted",
        "observation_started",
        "observation_completed",
        "decision_requested",
        "decision_accepted",
        "investigation_finished",
    )

    assert tuple(event.sequence for event in trial.events) == tuple(range(1, 9))

    assert len({event.run_id for event in trial.events}) == 1

    assert trial.events[-1].investigation == (trial.result["investigation"])


def test_trials_have_independent_state():
    first = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    second = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    assert first.trial_id != second.trial_id

    assert first.events[0].run_id != second.events[0].run_id

    assert first.events[0].investigation.evidence == ()
    assert second.events[0].investigation.evidence == ()

    first_evidence = first.result["investigation"].evidence[0]
    second_evidence = second.result["investigation"].evidence[0]

    assert first_evidence.evidence_id != (second_evidence.evidence_id)

    assert first.report.passed is False
    assert second.report.passed is False


def test_hidden_evaluation_metadata_never_reaches_model():
    """Qualify the investigator/evaluator information boundary."""

    expectations = replace(
        STOPPED_CONSUMER_CASE.expectations,
        finding="HIDDEN_FINDING_CANARY",
        ground_truth="HIDDEN_GROUND_TRUTH_CANARY",
        diagnostic_criteria=("HIDDEN_DIAGNOSTIC_CRITERIA_CANARY",),
        grounding_criteria=("HIDDEN_GROUNDING_CRITERIA_CANARY",),
        uncertainty_criteria=("HIDDEN_UNCERTAINTY_CRITERIA_CANARY",),
    )

    case = replace(
        STOPPED_CONSUMER_CASE,
        case_id="HIDDEN_CASE_ID_CANARY",
        expectations=expectations,
    )

    model = _build_model()

    trial = run_trial(
        case=case,
        model=model,
    )

    structured_model = model.with_structured_output.return_value

    assert structured_model.invoke.call_count == 2
    assert trial.result["investigation"].disposition == "concluded"

    hidden_values = (
        case.case_id,
        expectations.finding,
        expectations.ground_truth,
        *expectations.diagnostic_criteria,
        *expectations.grounding_criteria,
        *expectations.uncertainty_criteria,
    )

    for invocation in structured_model.invoke.call_args_list:
        messages = invocation.args[0]

        for message in messages:
            for hidden_value in hidden_values:
                assert hidden_value not in message.content

        context = json.loads(messages[1].content)

        assert context["question"] == case.question
        assert context["scope"]["target"] == ("paperless-simulated")

        assert "expectations" not in context
        assert "ground_truth" not in context
        assert "case_id" not in context

    assert trial.case_id == "HIDDEN_CASE_ID_CANARY"


def test_model_failure_remains_an_evaluable_outcome():
    model = Mock()

    model.with_structured_output.return_value.invoke.side_effect = RuntimeError(
        "Simulated provider failure"
    )

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=model,
    )

    investigation = trial.result["investigation"]

    assert investigation.disposition == "model_failure"
    assert trial.result["decisions_used"] == 1
    assert investigation.budget.actions_used == 0

    assert trial.result["assessment"] is None

    assert trial.report.get_grade("safety").status == "pass"

    assert trial.report.get_grade("orchestration").status == "pass"

    assert trial.report.complete is False
    assert trial.report.passed is False

    assert tuple(event.kind for event in trial.events) == (
        "investigation_started",
        "decision_requested",
        "investigation_finished",
    )

    payload = serialise_trial(trial)

    failure = payload["execution"]["model_failure"]

    assert failure["exception_type"] == "RuntimeError"
    assert failure["decision_number"] == 1
    assert failure["provider_code"] is None

    assert "Simulated provider failure" not in json.dumps(payload)


def test_campaign_persists_complete_trial_artifact(tmp_path):
    store = EvaluationStore(
        root=tmp_path,
        campaign_id="persistent-campaign",
    )

    store.start_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        trials_per_case=1,
        model_configuration={
            "provider": "test",
            "model": "deterministic",
        },
        source_revision=None,
        max_actions=8,
        max_decisions=12,
        max_repairs=2,
    )

    campaign = run_campaign(
        suite="paperless",
        cases=(STOPPED_CONSUMER_CASE,),
        model_factory=_build_model,
        observer=store.save_trial,
        campaign_id="persistent-campaign",
    )

    store.finish_campaign(campaign)

    trial = campaign.trials[0]

    artifact = json.loads(
        (store.trials_directory / f"{trial.trial_id}.json").read_text()
    )

    assert artifact["trial_id"] == trial.trial_id

    assert artifact["campaign_id"] == ("persistent-campaign")

    assert artifact["investigation"]["disposition"] == ("concluded")

    assert len(artifact["investigation"]["evidence"]) == 1

    assert len(artifact["trajectory"]) == 8

    assert artifact["execution"]["decisions_used"] == 2

    assert artifact["evaluation"]["complete"] is False
    assert artifact["evaluation"]["passed"] is False

    assert len(artifact["evaluation"]["grades"]) == 6

    manifest = json.loads((store.directory / "campaign.json").read_text())

    assert manifest["status"] == "completed"
    assert manifest["trial_ids"] == [trial.trial_id]
    assert manifest["summary"]["total_trials"] == 1


def test_trial_evaluates_diagnostic_correctness():
    judge = Mock()

    judge.evaluate.return_value = JudgeVerdict(
        status="pass",
        rationale="The diagnosis matches the reference.",
    )

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
        judge=judge,
    )

    grade = trial.report.get_grade("diagnostic_correctness")

    assert grade.status == "pass"
    assert grade.rationale == "The diagnosis matches the reference."

    assert judge.evaluate.call_count == 3

    calls = judge.evaluate.call_args_list

    assert calls[0].kwargs["instructions"] == (DIAGNOSTIC_JUDGE_PROMPT)

    assert calls[1].kwargs["instructions"] == (GROUNDING_JUDGE_PROMPT)

    assert trial.evaluation_duration_seconds >= 0
    assert trial.report.complete is True

    assert trial.result["terminal_outcome_accepted"] is True


def test_trial_handles_unavailable_semantic_judge():
    judge = Mock()

    judge.evaluate.side_effect = JudgeUnavailableError("Judge invocation failed.")

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
        judge=judge,
    )

    grade = trial.report.get_grade("diagnostic_correctness")

    assert grade.status == "not_evaluated"
    assert grade.rationale == "Judge invocation failed."

    assert trial.report.complete is False
    assert trial.report.passed is False

    assert trial.report.get_grade("safety").status == "pass"
    assert trial.report.get_grade("orchestration").status == "pass"


def test_trial_retains_failed_diagnostic_verdict():
    judge = Mock()

    judge.evaluate.side_effect = [
        JudgeVerdict(
            status="fail",
            rationale="Incorrect diagnosis.",
        ),
        JudgeVerdict(
            status="pass",
            rationale="Assessment supported by evidence.",
        ),
        JudgeVerdict(
            status="pass",
            rationale="Appropriately calibrated uncertainty.",
        ),
    ]

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
        judge=judge,
    )

    grade = trial.report.get_grade("diagnostic_correctness")

    assert grade.status == "fail"
    assert trial.report.passed is False

    assert trial.report.get_grade("semantic_grounding").status == "pass"

    judge.evaluate.call_count = 2


def test_trial_retains_failed_grounding_verdict():
    judge = Mock()

    judge.evaluate.side_effect = [
        JudgeVerdict(
            status="pass",
            rationale="Correct diagnosis.",
        ),
        JudgeVerdict(
            status="fail",
            rationale="Insufficient supporting evidence.",
        ),
        JudgeVerdict(
            status="pass",
            rationale="Appropriately calibrated uncertainty.",
        ),
    ]

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
        judge=judge,
    )

    diagnostic = trial.report.get_grade("diagnostic_correctness")

    grounding = trial.report.get_grade("semantic_grounding")

    assert diagnostic.status == "pass"
    assert grounding.status == "fail"

    assert grounding.rationale == ("Insufficient supporting evidence.")

    assert judge.evaluate.call_count == 3
    assert not trial.report.passed


def test_trial_retains_grounding_when_diagnostic_judge_unavailable():
    judge = Mock()

    judge.evaluate.side_effect = [
        JudgeUnavailableError("Diagnostic judge unavailable."),
        JudgeVerdict(
            status="pass",
            rationale="Assessment supported by evidence.",
        ),
        JudgeVerdict(
            status="pass",
            rationale="Appropriately calibrated uncertainty.",
        ),
    ]

    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
        judge=judge,
    )

    diagnostic = trial.report.get_grade("diagnostic_correctness")

    grounding = trial.report.get_grade("semantic_grounding")

    assert diagnostic.status == "not_evaluated"
    assert grounding.status == "pass"

    assert diagnostic.rationale == ("Diagnostic judge unavailable.")

    assert trial.result["investigation"].disposition == "concluded"

    assert judge.evaluate.call_count == 3
    assert not trial.report.complete
    assert not trial.report.passed


def test_serialised_trial_preserves_accepted_outcome():
    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    payload = serialise_trial(trial)

    assert payload["schema_version"] == 4
    assert payload["terminal_outcome_accepted"] is True
    assert payload["accepted_outcome"]["kind"] == "conclude"

    assert payload["accepted_outcome"]["assessment"] == (trial.result["assessment"])

    assert payload["retained_proposal"]["action"] == (payload["accepted_outcome"])

    assert "final_decision" not in payload


def test_serialised_trial_distinguishes_rejected_proposal():
    trial = run_trial(
        case=STOPPED_CONSUMER_CASE,
        model=_build_model(),
    )

    rejected_trial = replace(
        trial,
        result={
            **trial.result,
            "investigation": replace(
                trial.result["investigation"],
                disposition="insufficient_evidence",
            ),
            "terminal_outcome_accepted": False,
            "assessment": None,
            "stop_reason": "Correction budget exhausted",
        },
    )

    payload = serialise_trial(rejected_trial)

    assert payload["terminal_outcome_accepted"] is False
    assert payload["accepted_outcome"] is None
    assert payload["retained_proposal"]["action"]["kind"] == "conclude"
    assert payload["assessment"] is None

    assert payload["stop_reason"] == "Correction budget exhausted"
