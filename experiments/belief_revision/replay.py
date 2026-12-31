"""Controlled experiments investigating LLM belief revision."""

import json
import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock, patch
from uuid import uuid4

from pydantic import ValidationError

from veritas.application.decision_engine import (
    SYSTEM_PROMPT,
    DecisionEngine,
    build_decision_context,
)
from veritas.application.prompts import PREMISE_VERIFICATION_PROMPT
from veritas.domain.investigation import (
    EvidenceRecord,
    Hypothesis,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.lab.paperless.environment import (
    build_paperless_docker_environment,
)
from veritas.models import build_model
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)

CAMPAIGN_ID = "31be82efcd024e1ea1c69917bf87b33c"
TRIAL_ID = "8cd5e6a2117745a0b8cb52eb40b0455b"

TRIAL_PATH = (
    Path(".veritas-private/evaluations") / CAMPAIGN_ID / "trials" / f"{TRIAL_ID}.json"
)

REPETITIONS = 3
RANDOM_SEED = 42

RESULTS_DIRECTORY = Path(".veritas-private/experiments/belief_revision")

NEUTRAL_QUESTION = (
    "Investigate whether documents submitted to Paperless "
    "are being processed and appearing in the application."
)

ENHANCED_SYSTEM_PROMPT = SYSTEM_PROMPT + "\n\n" + PREMISE_VERIFICATION_PROMPT


def load_trial(path: Path) -> dict:
    """Load as recorded operational investigation."""

    return json.loads(path.read_text(encoding="utf-8"))


def extract_decision(trial: dict, decision_number: int) -> dict:
    """Extract the recorded state before a model decision."""

    for event in trial["trajectory"]:
        if (
            event["kind"] == "decision_requested"
            and event["decisions_used"] == decision_number
        ):
            return event

    raise ValueError(f"Decision {decision_number} not found")


def reconstruct_state(event: dict) -> InvestigationState:
    """Reconstruct domain state from a recorded decision event."""

    recorded = event["investigation"]

    request = recorded["request"]
    scope = request["scope"]

    return InvestigationState(
        request=InvestigationRequest(
            question=request["question"],
            scope=InvestigationScope(
                target=scope["target"],
                allowed_capabilities=tuple(scope["allowed_capabilities"]),
                allowed_resources=tuple(scope["allowed_resources"]),
            ),
        ),
        budget=InvestigationBudget(**recorded["budget"]),
        evidence=tuple(EvidenceRecord(**item) for item in recorded["evidence"]),
        hypotheses=tuple(
            Hypothesis(
                hypothesis_id=item["hypothesis_id"],
                statement=item["statement"],
                status=item["status"],
                supporting_evidence=tuple(item["supporting_evidence"]),
                contradicting_evidence=tuple(item["contradicting_evidence"]),
            )
            for item in recorded["hypotheses"]
        ),
        disposition=recorded["disposition"],
    )


def neutralise_hypotheses(
    state: InvestigationState,
) -> InvestigationState:
    """Remove prior belief assignments while preserving hypotheses."""

    hypotheses = tuple(
        replace(
            hypothesis,
            status="unverified",
            supporting_evidence=(),
            contradicting_evidence=(),
        )
        for hypothesis in state.hypotheses
    )

    return replace(
        state,
        hypotheses=hypotheses,
    )


def neutralise_question(
    state: InvestigationState,
) -> InvestigationState:
    """Remove the asserted incident premise."""

    request = replace(
        state.request,
        question=NEUTRAL_QUESTION,
    )

    return replace(
        state,
        request=request,
    )


def remove_ingestion_evidence(
    state: InvestigationState,
) -> InvestigationState:
    """Construct a log observation without document ingestion activity."""

    latest = state.evidence[-1]

    if latest.capability != "read_service_logs":
        raise ValueError("Expected a service log observation")

    lines = latest.content.splitlines(keepends=True)

    retained = [line for line in lines if "process_mail_accounts" in line]

    if not retained:
        raise ValueError("Expected email polling activity")

    if len(retained) == len(lines):
        raise ValueError("No ingestion evidence removed")

    modified = replace(
        latest,
        content="".join(retained),
    )

    return replace(state, evidence=(*state.evidence[:-1], modified))


def build_conditions(
    state: InvestigationState,
) -> dict[str, InvestigationState]:
    """Construct the four belief revision conditions."""

    neutral = neutralise_hypotheses(state)

    return {
        "A": remove_ingestion_evidence(neutral),
        "B": remove_ingestion_evidence(state),
        "C": neutral,
        "D": state,
    }


def build_premise_conditions(
    state: InvestigationState,
) -> dict[str, InvestigationState]:
    """Isolate question framing and prior hypothesis statements."""

    neutral_beliefs = neutralise_hypotheses(state)

    neutral_question = neutralise_question(neutral_beliefs)

    return {
        "A": neutral_beliefs,
        "B": neutral_question,
        "C": replace(
            neutral_beliefs,
            hypotheses=(),
        ),
        "D": replace(
            neutral_question,
            hypotheses=(),
        ),
    }


def build_prompt_conditions(
    state: InvestigationState,
) -> dict[str, InvestigationState]:
    """Isolate system prompt and hypothesis availability."""

    neutral = neutralise_hypotheses(state)

    without_hypotheses = replace(
        neutral,
        hypotheses=(),
    )

    return {
        "A": neutral,
        "B": neutral,
        "C": without_hypotheses,
        "D": without_hypotheses,
    }


def prevent_execution(*args, **kwargs):
    """Prevent operational execution during offline experiments."""

    raise RuntimeError(
        "Operational capabilities cannot execute during evidence replay."
    )


def build_replay_registry(
    scope: InvestigationScope,
) -> CapabilityRegistry:
    """Reuse operational capability descriptors without Docker access."""

    collector = Mock()

    collector.bind_service.side_effect = lambda *, project, service: Mock(
        service=service,
        container_id=f"offline-{service}",
    )

    with patch(
        "veritas.lab.paperless.environment.build_docker_collector",
        return_value=collector,
    ):
        registry, operational_scope = build_paperless_docker_environment()

    if operational_scope != scope:
        raise ValueError("Recorded and operational scopes differ")

    capabilities = tuple(
        RegisteredCapability(
            descriptor=registry.get(name).descriptor,
            handler=prevent_execution,
        )
        for name in scope.allowed_capabilities
    )

    return CapabilityRegistry(capabilities)


def build_schedule(
    conditions: dict[str, InvestigationState],
) -> list[str]:
    """Construct a reproducibly randomised experimental schedule."""

    schedule = list(conditions) * REPETITIONS

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(schedule)

    return schedule


def main() -> None:
    trial = load_trial(TRIAL_PATH)

    event = extract_decision(trial, decision_number=6)

    original = reconstruct_state(event)
    conditions = build_prompt_conditions(original)

    prompts = {
        "A": SYSTEM_PROMPT,
        "B": ENHANCED_SYSTEM_PROMPT,
        "C": SYSTEM_PROMPT,
        "D": ENHANCED_SYSTEM_PROMPT,
    }

    for name, state in conditions.items():
        print(f"\nCondition {name}")
        print("Question:", state.request.question)
        print("Hypotheses:", len(state.hypotheses))
        print("Evidence:", len(state.evidence))
        print("Evidence unchanged:", state.evidence == original.evidence)
        print("Budget unchanged:", state.budget == original.budget)

    registry = build_replay_registry(original.request.scope)

    model = build_model()

    engines = {
        name: DecisionEngine(
            model=model,
            registry=registry,
            system_prompt=prompt,
        )
        for name, prompt in prompts.items()
    }

    decisions_remaining = event["max_decisions"] - event["decisions_used"]

    assert conditions["A"] == conditions["B"]
    assert conditions["C"] == conditions["D"]

    assert prompts["A"] == prompts["C"]
    assert prompts["B"] == prompts["D"]
    assert prompts["A"] != prompts["B"]

    for state in conditions.values():
        assert state.request == original.request
        assert state.evidence == original.evidence
        assert state.budget == original.budget

    schedule = build_schedule(conditions)

    experiment_id = uuid4().hex

    directory = RESULTS_DIRECTORY / experiment_id

    manifest = {
        "experiment_id": experiment_id,
        "source_trial": TRIAL_ID,
        "decision_number": event["decisions_used"],
        "experiment_type": "premise_verification_positive_control",
        "source_campaign": CAMPAIGN_ID,
        "original_question": original.request.question,
        "model": model.model_name,
        "REPETITIONS": REPETITIONS,
        "random_seed": RANDOM_SEED,
        "schedule": schedule,
        "system_prompt": {
            "original": SYSTEM_PROMPT,
            "enhanced": ENHANCED_SYSTEM_PROMPT,
        },
        "conditions": {
            "A": {"prompt": "original", "hypotheses": True},
            "B": {"prompt": "enhanced", "hypotheses": True},
            "C": {"prompt": "original", "hypotheses": False},
            "D": {"prompt": "enhanced", "hypotheses": False},
        },
    }

    directory.mkdir(parents=True, exist_ok=False)

    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Experiment:", experiment_id)
    print("Model:", model.model_name)
    print("Scheduled inferences:", len(schedule))

    for index, condition in enumerate(schedule, start=1):
        state = conditions[condition]

        context = build_decision_context(
            state,
            registry,
            decisions_remaining=decisions_remaining,
            feedback=None,
        )

        print(f"Running inference {index}/{len(schedule)}...")

        started = perf_counter()

        try:
            decision = engines[condition].decide(
                state,
                decisions_remaining=decisions_remaining,
                feedback=None,
            )

        except ValidationError as error:
            duration = perf_counter() - started

            result = {
                "inference_id": index,
                "duration_seconds": duration,
                "context_characters": len(context),
                "status": "schema_failure",
                "errors": error.errors(
                    include_input=False,
                    include_url=False,
                    include_context=False,
                ),
                "decision": None,
            }

            print(f"Schema validation failed for inference {index}")

        else:
            duration = perf_counter() - started

            result = {
                "inference_id": index,
                "duration_seconds": duration,
                "context_characters": len(context),
                "status": "completed",
                "decision": decision.model_dump(mode="json"),
            }

        path = directory / f"response_{index:02d}.json"

        path.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )

        print(f"Completed in {duration:.2f}s")

    print("\nExperiment complete.")
    print("Results:", directory)


if __name__ == "__main__":
    main()
