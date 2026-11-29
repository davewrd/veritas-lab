"""
AI Engineering: Capability registration and controlled tool exposure.

Verifies that the agent harness maintains an unambiguous registry
of executable capabilities and only exposes authorised capability
descriptions to the LLM.

These guarantees are tested independently of model behaviour.
"""

import pytest
from pydantic import BaseModel, ConfigDict

from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.investigation import InvestigationScope
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)


class EmptyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


def example_handler(
    environment: str,
    target: str,
    parameters: BaseModel,
) -> CapabilityResult:
    return CapabilityResult(
        status="observed",
        content=f"Observed {target} in {environment}",
    )


@pytest.fixture
def capability():
    return RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="example_capability",
            description="Collect an operational observation.",
            target_kind="resource",
            parameters=EmptyParameters,
        ),
        handler=example_handler,
    )


@pytest.fixture
def registry(capability):
    return CapabilityRegistry((capability,))


def test_registry_contains_registered_capability(registry):
    assert registry.contains("example_capability")
    assert not registry.contains("unknown_capability")


def test_registry_retrieves_capability(registry, capability):
    assert registry.get("example_capability") == capability


def test_registry_rejects_unknown_capability(registry):
    with pytest.raises(ValueError, match="Unknown capability"):
        registry.get("unknown_capability")


def test_registry_rejects_duplicate_registration(capability):
    with pytest.raises(
        ValueError,
        match="Duplicate capability registration",
    ):
        CapabilityRegistry((capability, capability))


def test_registry_describes_authorised_capabilities(registry):
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=("example_capability",),
    )

    descriptions = registry.describe_authorised(scope)

    assert len(descriptions) == 1
    assert descriptions[0]["name"] == "example_capability"


def test_registry_excludes_unauthorised_capabilities(registry):
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=("unknown_capability",),
    )

    assert registry.describe_authorised(scope) == []


def test_registered_capability_requires_callable(capability):
    with pytest.raises(
        TypeError,
        match="Capability handler must be callable",
    ):
        RegisteredCapability(
            descriptor=capability.descriptor,
            handler="not a function",
        )
