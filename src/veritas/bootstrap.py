"""Composition of the adaptive investigation application."""

from langchain_core.language_models import BaseChatModel

from veritas.application.decision_engine import (
    SYSTEM_PROMPT,
    DecisionEngine,
)
from veritas.application.investigation_graph import InvestigationGraph
from veritas.runtime.admission import DecisionAdmission
from veritas.runtime.capabilities import CapabilityRegistry
from veritas.runtime.executor import CapabilityExecutor


def build_investigation_graph(
    *,
    model: BaseChatModel,
    registry: CapabilityRegistry,
    system_prompt: str = SYSTEM_PROMPT,
) -> InvestigationGraph:
    """Assemble the adaptive investigator without executing it.

    Copnnects model decision-making, deterministic admission,
    trusted capability execution and bounded orchestration.

    The caller supplies the model and capability registry.
    Construction does not initiate an investigation.
    """
    engine = DecisionEngine(
        model=model,
        registry=registry,
        system_prompt=system_prompt,
    )

    admission = DecisionAdmission(registry)

    executor = CapabilityExecutor(admission)

    return InvestigationGraph(
        engine=engine,
        executor=executor,
    )
