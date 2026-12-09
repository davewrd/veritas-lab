import os

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


def _build_model(
    *,
    provider: str,
    model: str | None = None,
) -> BaseChatModel:
    """Construct a chat model for an explicitly selected provider."""

    if provider == "openai":
        return ChatOpenAI(
            model=model or "gpt-5.1",
            use_responses_api=True,
            timeout=60,
            max_retries=1,
        )

    if provider == "ollama":
        return ChatOllama(
            model=model or "qwen3:8b",
            temperature=0,
            num_ctx=8192,
        )

    raise ValueError(f"Unsupported model provider: {provider}")


def build_model() -> BaseChatModel:
    """Construct the configured investigator model."""

    return _build_model(
        provider=os.getenv("VERITAS_PROVIDER", "openai"),
        model=os.getenv("VERITAS_MODEL"),
    )


def build_judge_model() -> BaseChatModel:
    """Construct an independently configured evaluation model."""

    return _build_model(
        provider=os.getenv("VERITAS_JUDGE_PROVIDER", "openai"),
        model=os.getenv("VERITAS_JUDGE_MODEL"),
    )
