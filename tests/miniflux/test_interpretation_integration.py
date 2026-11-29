from unittest.mock import Mock

import pytest

from veritas import interpretation
from veritas.domain.interpretation import EngineeringInterpretation


def test_interpretation_requests_structured_output(monkeypatch):
    result = {"example": "experimental result"}

    observations = {
        "database_contrast_supported": True,
    }

    report = EngineeringInterpretation(
        leading_finding="Credential mismatch supported.",
        remaining_uncertainty="Full functionality unverified.",
        next_justified_action="Perform functional validation.",
    )

    model = Mock()
    structured_model = Mock()

    model.with_structured_output.return_value = structured_model
    structured_model.invoke.return_value = report

    monkeypatch.setattr(
        interpretation,
        "verified_observations",
        Mock(return_value=observations),
    )

    monkeypatch.setattr(
        interpretation,
        "build_model",
        Mock(return_value=model),
    )

    actual_observations, actual_report = interpretation.interpret_experiment(result)

    model.with_structured_output.assert_called_once_with(EngineeringInterpretation)

    structured_model.invoke.assert_called_once()

    assert actual_observations == observations
    assert actual_report == report


def test_unstructured_model_response_is_rejected(monkeypatch):
    model = Mock()

    model.with_structured_output.return_value.invoke.return_value = (
        "Unexpected free-form response"
    )

    monkeypatch.setattr(
        interpretation,
        "verified_observations",
        Mock(return_value={}),
    )

    monkeypatch.setattr(
        interpretation,
        "build_model",
        Mock(return_value=model),
    )

    with pytest.raises(
        TypeError,
        match="valid engineering interpretation",
    ):
        interpretation.interpret_experiment({})
