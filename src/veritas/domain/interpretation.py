from pydantic import BaseModel, ConfigDict, Field


class EngineeringInterpretation(BaseModel):
    """Bounded, model-generated interpretation of verified evidence."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    leading_finding: str = Field(
        min_length=1,
        max_length=350,
        description=(
            "Explain the leading finding supported by the "
            "experimental evidence. Do not repeat the measurement table."
        ),
    )

    remaining_uncertainty: str = Field(
        min_length=1,
        max_length=350,
        description=(
            "Identify the important limitations, unresolved questions "
            "and findings that have not been verified."
        ),
    )

    next_justified_action: str = Field(
        min_length=1,
        max_length=350,
        description=(
            "Describe the next justified engineering action. "
            "Do not imply remediation has been approved."
        ),
    )
