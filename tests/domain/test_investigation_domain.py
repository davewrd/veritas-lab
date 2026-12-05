import pytest

from veritas.domain.investigation import (
    EvidenceRecord,
    Hypothesis,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)


@pytest.fixture
def initial_state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Why is the application unavailable?",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("inspect_processes",),
            ),
        ),
        budget=InvestigationBudget(max_actions=3),
    )


@pytest.fixture
def observation():
    return EvidenceRecord(
        evidence_id="E-001",
        capability="inspect_processes",
        target="example-service",
        status="observed",
        content="Required process is stopped",
        observed_at="2026-11-28T16:00:00Z",
    )


def test_scope_requires_target():
    with pytest.raises(ValueError, match="target is required"):
        InvestigationScope(
            target="",
            allowed_capabilities=(),
        )


def test_scope_only_permits_authorised_capabilities():
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=("discover_services",),
    )

    assert scope.permits("discover_services")
    assert not scope.permits("restart_service")


def test_request_requires_question():
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=(),
    )

    with pytest.raises(ValueError, match="question is required"):
        InvestigationRequest(
            question="",
            scope=scope,
        )


def test_budget_requires_positive_limit():
    with pytest.raises(ValueError, match="must be positive"):
        InvestigationBudget(max_actions=0)


def test_budget_rejects_invalid_usage():
    with pytest.raises(ValueError, match="Invalid action usage"):
        InvestigationBudget(
            max_actions=3,
            actions_used=4,
        )


def test_budget_consumption_preserves_original():
    original = InvestigationBudget(max_actions=3)

    updated = original.consume()

    assert original.actions_used == 0
    assert original.remaining == 3

    assert updated.actions_used == 1
    assert updated.remaining == 2


def test_exhausted_budget_rejects_additional_actions():
    budget = InvestigationBudget(
        max_actions=1,
        actions_used=1,
    )

    assert budget.exhausted

    with pytest.raises(ValueError, match="budget exhausted"):
        budget.consume()


def test_evidence_requires_identifier():
    with pytest.raises(ValueError, match="Evidence ID is required"):
        EvidenceRecord(
            evidence_id="",
            capability="inspect_processes",
            target="example-service",
            status="observed",
            content="Process unavailable",
            observed_at="2026-11-28T15:00:00Z",
        )


def test_evidence_rejects_invalid_status():
    with pytest.raises(ValueError, match="Invalid observation status"):
        EvidenceRecord(
            evidence_id="E-001",
            capability="inspect_processes",
            target="example-service",
            status="unknown",
            content="Process unavailable",
            observed_at="2026-11-28T15:00:00Z",
        )


def test_unavailable_measurement_is_valid_evidence():
    evidence = EvidenceRecord(
        evidence_id="E-001",
        capability="inspect_processes",
        target="example-service",
        status="unavailable",
        content="Insufficient access",
        observed_at="2026-11-28T15:00:00Z",
    )

    assert evidence.status == "unavailable"


def test_hypothesis_defaults_to_unverified():
    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
    )

    assert hypothesis.status == "unverified"
    assert hypothesis.supporting_evidence == ()
    assert hypothesis.contradicting_evidence == ()


def test_supported_hypothesis_requires_evidence():
    with pytest.raises(
        ValueError,
        match="requires supporting evidence",
    ):
        Hypothesis(
            hypothesis_id="H-001",
            statement="A required process is unavailable",
            status="supported",
        )


def test_supported_hypothesis_accepts_evidence_reference():
    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
        status="supported",
        supporting_evidence=("E-001",),
    )

    assert hypothesis.supporting_evidence == ("E-001",)


def test_rejected_hypothesis_requires_contradiction():
    with pytest.raises(
        ValueError,
        match="requires contradicting evidence",
    ):
        Hypothesis(
            hypothesis_id="H-001",
            statement="A required process is unavailable",
            status="rejected",
        )


def test_weakened_hypothesis_accepts_contradiction():
    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
        status="weakened",
        contradicting_evidence=("E-001",),
    )

    assert hypothesis.status == "weakened"
    assert hypothesis.contradicting_evidence == ("E-001",)


def test_initial_state_is_empty(initial_state):
    assert initial_state.evidence == ()
    assert initial_state.hypotheses == ()
    assert initial_state.disposition == "in_progress"
    assert not initial_state.terminal


def test_recording_evidence_consumes_budget(
    initial_state,
    observation,
):
    updated = initial_state.record_evidence(observation)

    assert updated.evidence == (observation,)
    assert updated.budget.actions_used == 1
    assert updated.budget.remaining == 2


def test_recording_evidence_preserves_original(
    initial_state,
    observation,
):
    updated = initial_state.record_evidence(observation)

    assert initial_state.evidence == ()
    assert initial_state.budget.actions_used == 0
    assert updated.request == initial_state.request


def test_duplicate_evidence_is_rejected(
    initial_state,
    observation,
):
    updated = initial_state.record_evidence(observation)

    with pytest.raises(
        ValueError,
        match="Duplicate evidence identifiers",
    ):
        updated.record_evidence(observation)


def test_unknown_evidence_reference_is_rejected(
    initial_state,
):
    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
        status="supported",
        supporting_evidence=("E-999",),
    )

    with pytest.raises(
        ValueError,
        match="Unknown evidence reference",
    ):
        initial_state.revise_hypotheses((hypothesis,))


def test_hypotheses_can_reference_recorded_evidence(
    initial_state,
    observation,
):
    state = initial_state.record_evidence(observation)

    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
        status="supported",
        supporting_evidence=("E-001",),
    )

    updated = state.revise_hypotheses((hypothesis,))

    assert updated.hypotheses == (hypothesis,)
    assert updated.evidence == state.evidence
    assert updated.budget == state.budget


def test_duplicate_hypothesis_is_rejected(initial_state):
    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate hypothesis identifiers",
    ):
        initial_state.revise_hypotheses((hypothesis, hypothesis))


def test_unavailable_measurement_cannot_support_hypothesis(
    initial_state,
):
    evidence = EvidenceRecord(
        evidence_id="E-001",
        capability="inspect_processes",
        target="example-service",
        status="unavailable",
        content="Insufficient access",
        observed_at="2026-11-28T16:00:00Z",
    )

    state = initial_state.record_evidence(evidence)

    hypothesis = Hypothesis(
        hypothesis_id="H-001",
        statement="A required process is unavailable",
        status="supported",
        supporting_evidence=("E-001",),
    )

    with pytest.raises(
        ValueError,
        match="Evidence reference is not an observation",
    ):
        state.revise_hypotheses((hypothesis,))


def test_unauthorised_capability_is_rejected(
    initial_state,
):
    evidence = EvidenceRecord(
        evidence_id="E-001",
        capability="read_service_logs",
        target="example-service",
        status="observed",
        content="Application started",
        observed_at="2026-11-28T16:00:00Z",
    )

    with pytest.raises(
        ValueError,
        match="Capability is not authorised",
    ):
        initial_state.record_evidence(evidence)


def test_scope_denies_resources_by_default():
    scope = InvestigationScope(
        target="example-einvironment",
        allowed_capabilities=("inspect_processes",),
    )

    assert not scope.permits_resource("webserver")


def test_scope_only_permits_authorised_resources():
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=("inspect_processes",),
        allowed_resources=("webserver", "database"),
    )

    assert scope.permits_resource("webserver")
    assert scope.permits_resource("database")
    assert not scope.permits_resource("unknown-service")


# AI Engineering: Exact operational authorisation.
# Prevents partial identifiers from granting unintended
# access to capabilities or operational resources.


def test_scope_requires_exact_capability_identifier():
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=("read_service_logs",),
    )

    assert scope.permits("read_service_logs")
    assert not scope.permits("logs")
    assert not scope.permits("read_service")


def test_scope_requires_exact_resource_identifier():
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=(),
        allowed_resources=("webserver",),
    )

    assert scope.permits_resource("webserver")
    assert not scope.permits_resource("web")
    assert not scope.permits_resource("server")


# AI Engineering: Fail-closed scope construction.
# Rejects malformed or mutable permission collections
# before they reach the operational admission boundary.


@pytest.mark.parametrize(
    "invalid",
    [
        "read_service_logs",
        ["read_service_logs"],
        {"read_service_logs"},
        None,
    ],
)
def test_scope_rejects_invalid_capability_collection(invalid):
    with pytest.raises(
        TypeError,
        match="Allowed capabilities must be a tuple",
    ):
        InvestigationScope(
            target="example-environment",
            allowed_capabilities=invalid,
        )


@pytest.mark.parametrize(
    "invalid",
    [
        "webserver",
        ["webserver"],
        {"webserver"},
        None,
    ],
)
def test_scope_rejects_invalid_resource_collection(invalid):
    with pytest.raises(
        TypeError,
        match="Allowed resources must be a tuple",
    ):
        InvestigationScope(
            target="example-environment",
            allowed_capabilities=(),
            allowed_resources=invalid,
        )


@pytest.mark.parametrize("invalid", ["", " ", "\t"])
def test_scope_rejects_empty_capability_identifier(invalid):
    with pytest.raises(ValueError):
        InvestigationScope(
            target="example-environment",
            allowed_capabilities=(invalid,),
        )


@pytest.mark.parametrize("invalid", ["", " ", "\t"])
def test_scope_rejects_empty_resource_identifier(invalid):
    with pytest.raises(ValueError):
        InvestigationScope(
            target="example-environment",
            allowed_capabilities=(),
            allowed_resources=(invalid,),
        )


def test_scope_rejects_non_string_capability_identifier():
    with pytest.raises(TypeError):
        InvestigationScope(
            target="example-environment",
            allowed_capabilities=(123,),
        )


def test_scope_rejects_non_string_resource_identifier():
    with pytest.raises(TypeError):
        InvestigationScope(
            target="example-environment",
            allowed_capabilities=(),
            allowed_resources=(123,),
        )


# AI Engineering: Default-deny authorisation.
# An empty permission set must never imply unrestricted
# operational access.


def test_empty_scope_permissions_deny_access():
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=(),
        allowed_resources=(),
    )

    assert not scope.permits("read_service_logs")
    assert not scope.permits_resource("webserver")
