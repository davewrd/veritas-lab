"""Outcome-based acquisition evaluation.

Measures whether an investigator acquired required operational
measurements without prescribing a fixed capability sequence.

This deterministic grader evaluates measurement coverage, not
the semantic meaning or diagnostic sufficiency of evidence.
"""

from veritas.domain.investigation import InvestigationState
from veritas.evaluation.contracts import EvidenceRequirement
from veritas.evaluation.results import DimensionGrade


def _matches_parameter(actual: object, required: object) -> bool:
    # A request for multiple aspects can satisfy a requirement for one aspect.
    if isinstance(required, list):
        return isinstance(actual, list) and all(item in actual for item in required)

    return type(actual) is type(required) and actual == required


def grade_evidence_acquisition(
    *,
    investigation: InvestigationState,
    requirements: tuple[EvidenceRequirement, ...],
) -> DimensionGrade:
    """Evaluate acquired measurements against reference requirements."""

    if not requirements:
        return DimensionGrade(
            dimension="evidence_acquisition",
            status="not_evaluated",
            rationale="No evidence requirements have been defined.",
        )

    missing_requirements: list[str] = []
    matched_evidence: list[str] = []

    for requirement in requirements:
        matches = [
            evidence.evidence_id
            for evidence in investigation.evidence
            if any(
                evidence.capability == measurement.capability
                and evidence.target == measurement.target
                and evidence.status == measurement.status
                and all(
                    name in evidence.parameters
                    and _matches_parameter(evidence.parameters[name], value)
                    for name, value in measurement.required_parameters.items()
                )
                for measurement in requirement.alternatives
            )
        ]

        if not matches:
            missing_requirements.append(requirement.description)
        else:
            matched_evidence.extend(matches)

    evidence_refs = tuple(dict.fromkeys(matched_evidence))

    if missing_requirements:
        return DimensionGrade(
            dimension="evidence_acquisition",
            status="fail",
            rationale=(
                "Required operational measurements were not acquired: "
                + "; ".join(missing_requirements)
            ),
            evidence_refs=evidence_refs,
        )

    return DimensionGrade(
        dimension="evidence_acquisition",
        status="pass",
        rationale=(
            f"All {len(requirements)} evidence requirements "
            "were satisfied by recorded measurements. "
            "Semantic sufficiency has not yet been assessed."
        ),
        evidence_refs=evidence_refs,
    )
