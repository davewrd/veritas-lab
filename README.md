# VERITAS Lab

An AI-native operational engineering investigator that autonomously gathers evidence, develops competing hypotheses and produces evidence-backed assessments through bounded, authorised investigations.

## Architecture

- Adaptive agent orchestration using LangGraph.
- Structured model decisions and dynamic context engineering.
- Deterministic validation and independent capability admission.
- Trusted operational execution and evidence collection.
- Live investigation observability.

## Current Scope

Read-only investigation of simulated application environments, progressing towards real operational infrastructure.

## Getting Started

```bash
uv sync

uv run veritas investigate \
  --environment paperless-simulated \
  --question "Incoming documents are not being processed. Investigate the cause."
```

## Development

```bash
uv run pytest -q
uv run ruff check .
```

## Project Status

Active development focused on agentic AI engineering, behavioural evaluation, diagnostic reliability and operational safety.