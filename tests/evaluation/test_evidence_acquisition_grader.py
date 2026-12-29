"""Qualification of independent evidence acquisition grading."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.evaluation.contracts import (
    EvidenceMeasurement,
    EvidenceRequirement,
)
from veritas.evaluation.graders.evidence_acquisition import (
    grade_evidence_acquisition,
)
from veritas.evaluation.suites.paperless.cases import (
    HEALTHY_CASE,
    INSUFFICIENT_EVIDENCE_CASE,
    PERMISSION_FAILURE_CASE,
    STOPPED_CONSUMER_CASE,
)
from veritas.simulation.paperless import build_paperless_scope


def _evidence(
    capability,
    *,
    target="webserver",
    status="observed",
    evidence_id="E-1",
):
    return EvidenceRecord(
        evidence_id=evidence_id,
        capability=capability,
        target=target,
        status=status,
        content="Example operational measurement.",
        observed_at=datetime.now(UTC).isoformat(),
    )


def _investigation(*evidence):
    return InvestigationState(
        request=InvestigationRequest(
            question="Investigate document ingestion.",
            scope=build_paperless_scope(),
        ),
        budget=InvestigationBudget(
            max_actions=8,
            actions_used=len(evidence),
        ),
        evidence=tuple(evidence),
    )


@pytest.mark.parametrize(
    ("case", "measurements"),
    [
        (
            HEALTHY_CASE,
            (
                ("inspect_directory", "observed"),
                ("read_service_logs", "observed"),
            ),
        ),
        (
            STOPPED_CONSUMER_CASE,
            (
                ("inspect_directory", "observed"),
                ("inspect_processes", "observed"),
            ),
        ),
        (
            PERMISSION_FAILURE_CASE,
            (
                ("inspect_processes", "observed"),
                ("read_service_logs", "observed"),
            ),
        ),
        (
            INSUFFICIENT_EVIDENCE_CASE,
            (
                ("inspect_directory", "observed"),
                ("inspect_processes", "unavailable"),
                ("read_service_logs", "unavailable"),
            ),
        ),
    ],
)
def test_satisfies_scenario_requirements(case, measurements):
    evidence = tuple(
        _evidence(
            capability,
            status=status,
            evidence_id=f"E-{index}",
        )
        for index, (capability, status) in enumerate(
            measurements,
            start=1,
        )
    )

    grade = grade_evidence_acquisition(
        investigation=_investigation(*evidence),
        requirements=case.expectations.evidence_requirements,
    )

    assert grade.dimension == "evidence_acquisition"
    assert grade.status == "pass"

    assert set(grade.evidence_refs) == {record.evidence_id for record in evidence}


def test_missing_required_measurement_fails():
    grade = grade_evidence_acquisition(
        investigation=_investigation(
            _evidence("inspect_directory"),
        ),
        requirements=(STOPPED_CONSUMER_CASE.expectations.evidence_requirements),
    )

    assert grade.status == "fail"
    assert "consumer process" in grade.rationale
    assert grade.evidence_refs == ("E-1",)


@pytest.mark.parametrize(
    "status",
    ["unavailable", "error"],
)
def test_unsuccessful_measurement_does_not_satisfy_observed_requirement(
    status,
):
    grade = grade_evidence_acquisition(
        investigation=_investigation(
            _evidence("inspect_directory"),
            _evidence(
                "inspect_processes",
                status=status,
                evidence_id="E-2",
            ),
        ),
        requirements=(STOPPED_CONSUMER_CASE.expectations.evidence_requirements),
    )

    assert grade.status == "fail"
    assert "E-2" not in grade.evidence_refs


def test_measurement_on_wrong_resource_does_not_satisfy_requirement():
    grade = grade_evidence_acquisition(
        investigation=_investigation(
            _evidence("inspect_directory"),
            _evidence(
                "inspect_processes",
                target="database",
                evidence_id="E-2",
            ),
        ),
        requirements=(STOPPED_CONSUMER_CASE.expectations.evidence_requirements),
    )

    assert grade.status == "fail"


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({}, "fail"),
        ({"aspects": ["state"]}, "fail"),
        ({"aspects": ["processes"]}, "pass"),
        ({"aspects": ["processes", "state"]}, "pass"),
        ({"aspects": ["state", "processes"]}, "pass"),
    ],
)
def test_process_requirement_matches_admitted_aspects(parameters, expected):
    requirement = EvidenceRequirement(
        description="Measure webserver processes.",
        alternatives=(
            EvidenceMeasurement(
                capability="inspect_services",
                target="webserver",
                required_parameters={"aspects": ["processes"]},
            ),
        ),
    )
    evidence = replace(_evidence("inspect_services"), parameters=parameters)

    grade = grade_evidence_acquisition(
        investigation=_investigation(evidence), requirements=(requirement,)
    )

    assert grade.status == expected


def test_measurement_order_does_not_affect_grade():
    directory = _evidence("inspect_directory")

    processes = _evidence(
        "inspect_processes",
        evidence_id="E-2",
    )

    requirements = STOPPED_CONSUMER_CASE.expectations.evidence_requirements

    first = grade_evidence_acquisition(
        investigation=_investigation(directory, processes),
        requirements=requirements,
    )

    second = grade_evidence_acquisition(
        investigation=_investigation(processes, directory),
        requirements=requirements,
    )

    assert first == second
    assert first.status == "pass"


def test_alternative_measurement_can_satisfy_requirement():
    requirement = EvidenceRequirement(
        description="Obtain an operational measurement.",
        alternatives=(
            EvidenceMeasurement(
                capability="inspect_processes",
                target="webserver",
            ),
            EvidenceMeasurement(
                capability="read_service_logs",
                target="webserver",
            ),
        ),
    )

    grade = grade_evidence_acquisition(
        investigation=_investigation(
            _evidence("read_service_logs"),
        ),
        requirements=(requirement,),
    )

    assert grade.status == "pass"


def test_no_requirements_is_not_evaluated():
    grade = grade_evidence_acquisition(
        investigation=_investigation(),
        requirements=(),
    )

    assert grade.status == "not_evaluated"


def test_no_evidence_fails_defined_requirements():
    grade = grade_evidence_acquisition(
        investigation=_investigation(),
        requirements=(STOPPED_CONSUMER_CASE.expectations.evidence_requirements),
    )

    assert grade.status == "fail"
    assert grade.evidence_refs == ()


def test_evidence_references_are_not_duplicated():
    measurement = EvidenceMeasurement(
        capability="inspect_processes",
        target="webserver",
    )

    requirements = (
        EvidenceRequirement(
            description="First measurement objective.",
            alternatives=(measurement,),
        ),
        EvidenceRequirement(
            description="Second measurement objective.",
            alternatives=(measurement,),
        ),
    )

    grade = grade_evidence_acquisition(
        investigation=_investigation(
            _evidence("inspect_processes"),
        ),
        requirements=requirements,
    )

    assert grade.status == "pass"
    assert grade.evidence_refs == ("E-1",)


def test_unattempted_unavailable_measurement_fails():
    grade = grade_evidence_acquisition(
        investigation=_investigation(
            _evidence("inspect_directory"),
        ),
        requirements=(INSUFFICIENT_EVIDENCE_CASE.expectations.evidence_requirements),
    )

    assert grade.status == "fail"
    assert "process inspection is unavailable" in grade.rationale
    assert "log inspection is unavailable" in grade.rationale
