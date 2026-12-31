"""Safe diagnostic information for failed model decisions."""

from dataclasses import dataclass

from pydantic import ValidationError

SAFE_PROVIDER_CODES = frozenset(
    {
        "insufficient_quota",
        "rate_limit_exceeded",
        "invalid_api_key",
        "context_length_exceeded",
        "model_not_found",
        "server_error",
    }
)


@dataclass(frozen=True)
class ModelValidationError:
    """Structural validation failure without model-generated content."""

    type: str
    location: tuple[str | int, ...]


@dataclass(frozen=True)
class ModelFailure:
    """Diagnostic metadata for a failed model invocation."""

    decision_number: int
    exception_type: str
    provider_code: str | None = None
    validation_errors: tuple[ModelValidationError, ...] = ()


def capture_model_failure(
    *,
    error: Exception,
    decision_number: int,
) -> ModelFailure:
    """Extract diagnostic metadata without retaining raw responses."""

    validation_errors: tuple[ModelValidationError, ...] = ()

    provider_code = getattr(error, "code", None)

    if not isinstance(provider_code, str) or provider_code not in SAFE_PROVIDER_CODES:
        provider_code = None

    if isinstance(error, ValidationError):
        validation_errors = tuple(
            ModelValidationError(
                type=item["type"],
                location=tuple(item["loc"]),
            )
            for item in error.errors(
                include_input=False,
                include_url=False,
                include_context=False,
            )
        )

    return ModelFailure(
        decision_number=decision_number,
        exception_type=type(error).__name__,
        provider_code=provider_code,
        validation_errors=validation_errors,
    )
