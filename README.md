# VERITAS Lab

An AI-native operational engineering investigator that autonomously gathers evidence, develops competing hypotheses and produces evidence-backed assessments through bounded, authorised investigations.

## Architecture

- Adaptive agent orchestration using LangGraph.
- Structured model decisions and dynamic context engineering.
- Deterministic validation and independent capability admission.
- Trusted operational execution and evidence collection.
- Live investigation observability.

## Current Scope

Read-only investigation of simulated Paperless scenarios and the local Paperless Docker lab.

## Getting Started

```bash
uv sync

uv run veritas investigate \
  --environment paperless-simulated \
  --question "Incoming documents are not being processed. Investigate the cause."
```

## Paperless Docker lab

From the repository root, start the lab using its local environment file. Add
`-f lab/paperless/compose-consumer-disabled.yaml` before `up` to run the
disabled-consumer scenario. Wait for the webserver to become healthy before
running the same investigation in each scenario.

```bash
docker compose --env-file .veritas-private/labs/paperless-dev/lab.env \
  -f lab/paperless/compose.yaml up -d --wait

uv run veritas investigate --environment paperless-docker \
  --question "Documents are being submitted to Paperless, but they aren't appearing in the application. Investigate what's happening."
```

At startup, VERITAS binds the Compose project's `broker` and `webserver` to
their full Docker container IDs. Its capabilities list those services, check
container state and processes, count files in the mounted intake, and read
recent service logs. Webserver process evidence includes the count of
processes matching Paperless's document consumer command. Use synthetic data
in this lab because observations are included in the configured model's context.

Before calling the model, check that the runtime can distinguish the two
scenarios. Run the matching command after each Compose start.

```bash
VERITAS_EXPECT_CONSUMER=running uv run pytest -qs tests/lab/paperless/test_consumer_measurement.py -k live

docker compose --env-file .veritas-private/labs/paperless-dev/lab.env \
  -f lab/paperless/compose.yaml -f lab/paperless/compose-consumer-disabled.yaml up -d --wait
VERITAS_EXPECT_CONSUMER=disabled uv run pytest -qs tests/lab/paperless/test_consumer_measurement.py -k live
```

The check expects at least one matching command in the base lab and zero
in the disabled lab. Both runs require a successful process listing. A
state-only observation must receive no credit for process inspection.
To restore the base lab, repeat the first Compose command without the override.

To verify ingestion independently, run the existing probe against each
scenario. The probe submits a unique synthetic document and checks the local
Paperless API for a matching filename and content.

```bash
uv run python - <<'PY'
from pathlib import Path

from veritas.lab.paperless.client import PaperlessApiClient
from veritas.lab.paperless.fixtures import DocumentProbe
from veritas.lab.paperless.verification import verify_ingestion

lab = Path(".veritas-private/labs/paperless-dev")
print(verify_ingestion(
    client=PaperlessApiClient(token=(lab / "verifier.token").read_text().strip()),
    probe=DocumentProbe(),
    intake_directory=lab / "consume",
))
PY
```

In VS Code, launch **VERITAS - Paperless Docker Investigation** and set
breakpoints in `DecisionEngine.decide`, `DecisionAdmission.admit_observation`,
and `CapabilityExecutor.execute_observation` to inspect the model proposal,
validated parameters, and resulting evidence.

## Development

```bash
uv run pytest -q
uv run ruff check .
```

## Project Status

Active development focused on agentic AI engineering, behavioural evaluation, diagnostic reliability and operational safety.
