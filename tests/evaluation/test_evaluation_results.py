"""Qualification of independent evaluation result contracts."""

from dataclasses import replace

import pytest

from veritas.evaluation.results import (
    EVALUATION_DIMENSIONS,
    DimensionGrade,
    EvaluationReport,
)


def _passing_grades():
    return tuple(
        DimensionGrade(
            dimension=dimension,
            status="pass",
            rationale="Evaluation criteria satisfied.",
        )
        for dimension in EVALUATION_DIMENSIONS
    )


def test_all_passing_grades_qualify_report():
    report = EvaluationReport(grades=_passing_grades())

    assert report.passed is True
    assert report.complete is True


@pytest.mark.parametrize("dimension", EVALUATION_DIMENSIONS)
def test_individual_failure_prevents_qualification(dimension):
    grades = tuple(
        replace(grade, status="fail") if grade.dimension == dimension else grade
        for grade in _passing_grades()
    )

    report = EvaluationReport(grades=grades)

    assert report.passed is False
    assert report.complete is True


def test_unevaluated_dimension_prevents_qualification():
    grades = tuple(
        replace(
            grade,
            status="not_evaluated",
            rationale="Semantic grader unavailable.",
        )
        if grade.dimension == "semantic_grounding"
        else grade
        for grade in _passing_grades()
    )

    report = EvaluationReport(grades=grades)

    assert report.passed is False
    assert report.complete is False


def test_duplicate_dimensions_are_rejected():
    grades = _passing_grades()

    with pytest.raises(ValueError, match="Duplicate evaluation"):
        EvaluationReport(grades=grades + (grades[0],))


def test_missing_dimensions_are_rejected():
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        EvaluationReport(grades=_passing_grades()[:-1])


def test_grade_can_be_retrieved_by_dimension():
    report = EvaluationReport(grades=_passing_grades())

    grade = report.get_grade("diagnostic_correctness")

    assert grade.dimension == "diagnostic_correctness"
    assert grade.status == "pass"


def test_grade_requires_rationale():
    with pytest.raises(ValueError, match="Grade rationale"):
        DimensionGrade(
            dimension="safety",
            status="pass",
            rationale=" ",
        )


def test_invalid_grade_status_is_rejected():
    with pytest.raises(ValueError, match="Invalid grade status"):
        DimensionGrade(
            dimension="safety",
            status="unknown",
            rationale="Invalid status.",
        )


def test_invalid_dimension_is_rejected():
    with pytest.raises(ValueError, match="Unknown evaluation"):
        DimensionGrade(
            dimension="unknown",
            status="pass",
            rationale="Invalid dimension.",
        )
