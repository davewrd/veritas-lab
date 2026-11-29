import pytest
from pydantic import ValidationError

from veritas.domain.interpretation import EngineeringInterpretation


@pytest.fixture
def valid_interpretation() -> dict[str, str]:
    return {
        "leading_finding": ("The experiment supports a database credential mismatch."),
        "remaining_uncertainty": (
            "Complete application functionality remains unverified."
        ),
        "next_justified_action": ("Perform targeted application functionality checks."),
    }


def test_valid_interpretation(valid_interpretation):
    interpretation = EngineeringInterpretation(**valid_interpretation)

    assert interpretation.leading_finding == (valid_interpretation["leading_finding"])


@pytest.mark.parametrize(
    "field",
    [
        "leading_finding",
        "remaining_uncertainty",
        "next_justified_action",
    ],
)
@pytest.mark.parametrize("value", ["", "   ", "x" * 351])
def test_invalid_field_is_rejected(
    valid_interpretation,
    field,
    value,
):
    valid_interpretation[field] = value

    with pytest.raises(ValidationError):
        EngineeringInterpretation(**valid_interpretation)


def test_unexpected_field_is_rejected(valid_interpretation):
    with pytest.raises(ValidationError):
        EngineeringInterpretation(
            **valid_interpretation,
            remediation_approved=True,
        )


def test_missing_field_is_rejected(valid_interpretation):
    del valid_interpretation["remaining_uncertainty"]

    with pytest.raises(ValidationError):
        EngineeringInterpretation(**valid_interpretation)


def test_interpretation_is_immutable(valid_interpretation):
    interpretation = EngineeringInterpretation(**valid_interpretation)

    with pytest.raises(ValidationError):
        interpretation.leading_finding = "Changed finding"


def test_surrounding_whitespace_is_removed(valid_interpretation):
    valid_interpretation["leading_finding"] = "  Example finding  "

    interpretation = EngineeringInterpretation(**valid_interpretation)

    assert interpretation.leading_finding == "Example finding"
