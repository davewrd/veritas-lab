import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)


class ExampleParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(ge=1, le=200)


@pytest.fixture
def descriptor():
    return CapabilityDescriptor(
        name="example_capability",
        description="Collect an operational observation.",
        target_kind="resource",
        parameters=ExampleParameters,
    )


def test_capability_requires_name():
    with pytest.raises(ValueError, match="name is required"):
        CapabilityDescriptor(
            name="",
            description="Collect an observation.",
            target_kind="resource",
            parameters=ExampleParameters,
        )


def test_capability_requires_description():
    with pytest.raises(ValueError, match="description is required"):
        CapabilityDescriptor(
            name="example_capability",
            description="",
            target_kind="resource",
            parameters=ExampleParameters,
        )


def test_capability_rejects_invalid_target_kind():
    with pytest.raises(ValueError, match="Invalid capability target kind"):
        CapabilityDescriptor(
            name="example_capability",
            description="Collect an observation.",
            target_kind="unknown",
            parameters=ExampleParameters,
        )


def test_capability_requires_parameter_model():
    with pytest.raises(TypeError, match="Pydantic model class"):
        CapabilityDescriptor(
            name="example_capability",
            description="Collect an observation.",
            target_kind="resource",
            parameters=dict,
        )


def test_descriptor_exposes_capability_metadata(descriptor):
    description = descriptor.describe()

    assert description["name"] == "example_capability"
    assert description["target_kind"] == "resource"
    assert description["description"] == descriptor.description


def test_descriptor_exposes_parameter_schema(descriptor):
    schema = descriptor.describe()["parameters"]

    assert schema["properties"]["limit"]["minimum"] == 1
    assert schema["properties"]["limit"]["maximum"] == 200
    assert schema["additionalProperties"] is False


def test_capability_parameters_accept_valid_values(descriptor):
    parameters = descriptor.parameters.model_validate({"limit": 100})

    assert parameters.limit == 100


def test_capability_parameters_reject_invalid_values(descriptor):
    with pytest.raises(ValidationError):
        descriptor.parameters.model_validate({"limit": 5000})


def test_capability_parameters_reject_unexpected_fields(descriptor):
    with pytest.raises(ValidationError):
        descriptor.parameters.model_validate({"limit": 100, "command": "restart"})


def test_capability_result_accepts_observation():
    result = CapabilityResult(
        status="observed",
        content="Process stopped",
    )

    assert result.status == "observed"
    assert result.content == "Process stopped"


def test_capability_result_rejects_invalid_status():
    with pytest.raises(
        ValueError,
        match="Invalid capability result",
    ):
        CapabilityResult(
            status="unknown",
            content="Process stopped",
        )


def test_capability_result_requires_content():
    with pytest.raises(
        ValueError,
        match="Capability result content is required",
    ):
        CapabilityResult(
            status="observed",
            content="",
        )


# Strict capability contracts.
#
# Prevents the registration of operational capabilities
# whose parameter schemas silently accept or discard
# unexpected model-generated arguments.


@pytest.mark.parametrize("extra_policy", [None, "ignore", "allow"])
def test_descriptor_rejects_permissive_parameter_schema(extra_policy):
    class Parameters(BaseModel):
        model_config = ConfigDict(extra=extra_policy)

        limit: int

    with pytest.raises(
        ValueError,
        match="Capability parameter schema must forbid extra fields",
    ):
        CapabilityDescriptor(
            name="example_capability",
            description="Collect an observation.",
            target_kind="resource",
            parameters=Parameters,
        )


def test_descriptor_accepts_strict_parameter_schema(descriptor):
    assert descriptor.parameters is ExampleParameters


def test_capability_parameters_reject_type_coercion(descriptor):
    with pytest.raises(ValidationError):
        descriptor.parameters.model_validate(
            {"limit": "100"},
            strict=True,
        )
