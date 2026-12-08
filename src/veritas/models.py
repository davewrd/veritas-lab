import os

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI


def build_model():
    provider = os.getenv("VERITAS_PROVIDER", "openai")

    if provider == "openai":
        return ChatOpenAI(
            model=os.getenv("VERITAS_MODEL", "gpt-5.1"),
            use_responses_api=True,
            timeout=60,
            max_retries=1,
        )

    if provider == "ollama":
        return ChatOllama(
            model=os.getenv("VERITAS_MODEL", "qwen3:8b"),
            temperature=0,
            num_ctx=8192,
        )

    raise ValueError(f"Unsupported model provider: {provider}")
