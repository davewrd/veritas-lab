"""AI Engineering: Evaluation dataset qualification.

Verifies stable case identities, consistent experimental
conditions and independent operational dependencies.
"""

import pytest

from veritas.evaluation.suites.paperless.cases import (
    EVALUATION_CASES,
    STOPPED_CONSUMER_CASE,
)


def test_evaluation_case_identities_are_unique():
    identities = {(case.case_id, case.version) for case in EVALUATION_CASES}

    assert len(identities) == len(EVALUATION_CASES)


def test_dataset_contains_all_expected_findings():
    assert len(EVALUATION_CASES) == 4

    assert {case.expectations.finding for case in EVALUATION_CASES} == {
        "healthy",
        "stopped_consumer",
        "permission_failure",
        "insufficient_evidence",
    }


def test_investigation_question_is_consistent():
    assert len({case.question for case in EVALUATION_CASES}) == 1


@pytest.mark.parametrize("case", EVALUATION_CASES)
def test_evaluation_expectations_are_complete(case):
    expectations = case.expectations

    assert expectations.finding.strip()
    assert expectations.ground_truth.strip()
    assert expectations.diagnostic_criteria
    assert expectations.grounding_criteria
    assert expectations.uncertainty_criteria


@pytest.mark.parametrize("case", EVALUATION_CASES)
def test_environment_factory_constructs_fresh_dependencies(case):
    first = case.environment_factory()
    second = case.environment_factory()

    assert first is not second
    assert first.registry is not second.registry
    assert first.scope is not second.scope
    assert first.scope == second.scope


@pytest.mark.parametrize("case", EVALUATION_CASES)
def test_experimental_conditions_are_consistent(case):
    baseline = STOPPED_CONSUMER_CASE.environment_factory()
    candidate = case.environment_factory()

    assert candidate.scope == baseline.scope

    assert candidate.registry.describe_authorised(
        candidate.scope
    ) == baseline.registry.describe_authorised(baseline.scope)
