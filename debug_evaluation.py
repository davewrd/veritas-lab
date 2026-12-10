from veritas.evaluation.campaign import run_campaign
from veritas.evaluation.judge import SemanticJudge
from veritas.evaluation.suites.paperless.cases import (
    STOPPED_CONSUMER_CASE,
)
from veritas.models import build_judge_model, build_model

judge = SemanticJudge(build_judge_model())

campaign = run_campaign(
    suite="paperless",
    cases=(STOPPED_CONSUMER_CASE,),
    model_factory=build_model,
    judge=judge,
    trials_per_case=1,
)

print(campaign)
