"""Application entry point for adaptive investigations."""

import sys

from veritas.adapters.docker.collector import DockerObservationError
from veritas.bootstrap import build_investigation_graph
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.lab.paperless.environment import (
    PAPERLESS_DOCKER,
    build_paperless_docker_environment,
)
from veritas.models import build_model
from veritas.presentation.autonomous import (
    AutonomousInvestigationPresenter,
)
from veritas.simulation.paperless import (
    build_paperless_registry,
    build_paperless_scope,
)


def run_investigation(
    *,
    environment: str,
    question: str,
) -> int:
    """Execute an investigation within a trusted environment."""

    if environment == "paperless-simulated":
        registry = build_paperless_registry()
        scope = build_paperless_scope()
    elif environment == PAPERLESS_DOCKER:
        try:
            registry, scope = build_paperless_docker_environment()
        except (DockerObservationError, ValueError, OSError) as error:
            print(f"Paperless lab unavailable: {error}", file=sys.stderr)
            return 1
    else:
        raise ValueError(f"Unsupported environment: {environment}")

    state = InvestigationState(
        request=InvestigationRequest(
            question=question,
            scope=scope,
        ),
        budget=InvestigationBudget(max_actions=8),
    )

    model = build_model()

    graph = build_investigation_graph(
        model=model,
        registry=registry,
    )

    with AutonomousInvestigationPresenter() as presenter:
        result = graph.investigate(
            investigation=state,
            max_decisions=12,
            max_repairs=2,
            observer=presenter,
        )

    if result["investigation"].disposition == "concluded":
        return 0

    return 1
