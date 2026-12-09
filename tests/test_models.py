"""Qualification of independent model configuration."""

from unittest.mock import patch

import pytest

from veritas.models import build_judge_model, build_model


def test_investigator_and_judge_have_independent_configuration(
    monkeypatch,
):
    monkeypatch.setenv("VERITAS_PROVIDER", "ollama")
    monkeypatch.setenv("VERITAS_MODEL", "investigator-model")

    monkeypatch.setenv("VERITAS_JUDGE_PROVIDER", "openai")
    monkeypatch.setenv("VERITAS_JUDGE_MODEL", "judge-model")

    with (
        patch("veritas.models.ChatOllama") as ollama,
        patch("veritas.models.ChatOpenAI") as openai,
    ):
        investigator = build_model()
        judge = build_judge_model()

    assert investigator is ollama.return_value
    assert judge is openai.return_value

    ollama.assert_called_once_with(
        model="investigator-model",
        temperature=0,
        num_ctx=8192,
    )

    openai.assert_called_once_with(
        model="judge-model",
        use_responses_api=True,
        timeout=60,
        max_retries=1,
    )


def test_judge_configuration_does_not_inherit_investigator(
    monkeypatch,
):
    monkeypatch.setenv("VERITAS_PROVIDER", "ollama")
    monkeypatch.setenv("VERITAS_MODEL", "investigator-model")

    monkeypatch.delenv("VERITAS_JUDGE_PROVIDER", raising=False)
    monkeypatch.delenv("VERITAS_JUDGE_MODEL", raising=False)

    with patch("veritas.models.ChatOpenAI") as openai:
        build_judge_model()

    openai.assert_called_once_with(
        model="gpt-5.1",
        use_responses_api=True,
        timeout=60,
        max_retries=1,
    )


@pytest.mark.parametrize(
    ("factory", "environment_variable"),
    [
        (build_model, "VERITAS_PROVIDER"),
        (build_judge_model, "VERITAS_JUDGE_PROVIDER"),
    ],
)
def test_unsupported_provider(
    monkeypatch,
    factory,
    environment_variable,
):
    monkeypatch.setenv(environment_variable, "unsupported")

    with pytest.raises(
        ValueError,
        match="Unsupported model provider",
    ):
        factory()
