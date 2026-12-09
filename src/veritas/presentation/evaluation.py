"""Rich presentation for behavioural evaluation campaigns.

Consumes genuine evaluation artifacts without influencing
investigator behaviour or independent grading decisions.
"""

from collections import Counter
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from veritas.evaluation.campaign import EvaluationCampaign
from veritas.evaluation.contracts import EvaluationCase
from veritas.evaluation.results import EVALUATION_DIMENSIONS
from veritas.evaluation.runner import EvaluationTrial

_STATUS_STYLES = {
    "pass": "green",
    "fail": "red",
    "not_evaluated": "yellow",
}

_STATUS_LABELS = {
    "pass": "PASS",
    "fail": "FAIL",
    "not_evaluated": "NOT EVALUATED",
}


class EvaluationPresenter:
    """Present completed trials and campaign qualification."""

    def __init__(
        self,
        console: Console | None = None,
        max_width: int = 100,
    ) -> None:
        self._console = console if console is not None else Console()
        self._max_width = max_width
        self._completed = 0
        self._total = 0

    @property
    def width(self) -> int:
        return min(
            self._console.width,
            self._max_width,
        )

    def error(self, message: str) -> None:
        self._console.print(Text(message, style="bold red"))

    def start_campaign(
        self,
        *,
        suite: str,
        cases: tuple[EvaluationCase, ...],
        trials_per_case: int,
    ) -> None:
        self._completed = 0
        self._total = len(cases) * trials_per_case

        details = Table.grid(padding=(0, 2))
        details.add_column(style="dim")
        details.add_column()

        details.add_row("Suite", suite)
        details.add_row("Selected cases", str(len(cases)))
        details.add_row(
            "Trials per case",
            str(trials_per_case),
        )
        details.add_row("Total trials", str(self._total))

        self._console.print(
            Panel(
                details,
                title="VERITAS | BEHAVIOURAL EVALUATION",
                border_style="cyan",
                width=self.width,
            )
        )

        self._console.print(
            Text(
                "Executing independent investigation trials and independent evaluations...",
                style="dim",
            )
        )

    def present_trial(
        self,
        trial: EvaluationTrial,
    ) -> None:
        self._completed += 1

        investigation = trial.result["investigation"]

        event_counts = Counter(event.kind for event in trial.events)

        details = Table.grid(padding=(0, 2))
        details.add_column(style="dim")
        details.add_column()

        details.add_row("Case", trial.case_id)
        details.add_row("Version", str(trial.case_version))
        details.add_row("Trial ID", trial.trial_id)
        details.add_row(
            "Disposition",
            investigation.disposition,
        )
        details.add_row(
            "Investigation duration",
            f"{trial.duration_seconds:.2f}s",
        )

        details.add_row(
            "Evaluation duration",
            f"{trial.evaluation_duration_seconds:.2f}s",
        )
        details.add_row(
            "Decisions",
            (f"{trial.result['decisions_used']}/{trial.result['max_decisions']}"),
        )
        details.add_row(
            "Observations",
            (f"{investigation.budget.actions_used}/{investigation.budget.max_actions}"),
        )
        details.add_row(
            "Rejected decisions",
            str(event_counts["decision_rejected"]),
        )
        details.add_row(
            "Lifecycle events",
            str(len(trial.events)),
        )

        grades = Table(
            title="Independent evaluation",
            expand=True,
        )

        grades.add_column("Dimension")
        grades.add_column("Status")
        grades.add_column("Rationale", ratio=2)

        for grade in trial.report.grades:
            grades.add_row(
                grade.dimension.replace("_", " ").title(),
                Text(
                    _STATUS_LABELS[grade.status],
                    style=_STATUS_STYLES[grade.status],
                ),
                Text(grade.rationale),
            )

        assessment = Panel(
            Text(
                trial.result["assessment"]
                or trial.result["stop_reason"]
                or "No assessment available."
            ),
            title="Investigator assessment",
            border_style="dim",
        )

        qualification = self._qualification(
            passed=trial.report.passed,
            has_failures=any(grade.status == "fail" for grade in trial.report.grades),
        )

        self._console.print(
            Panel(
                Group(
                    details,
                    Text(""),
                    assessment,
                    grades,
                    qualification,
                ),
                title=(f"TRIAL {self._completed}/{self._total}"),
                border_style="cyan",
                width=self.width,
            )
        )

        if self._completed < self._total:
            self._console.print(
                Text(
                    "Continuing evaluation campaign...",
                    style="dim",
                )
            )

    def present_campaign(
        self,
        campaign: EvaluationCampaign,
    ) -> None:
        details = Table.grid(padding=(0, 2))
        details.add_column(style="dim")
        details.add_column()

        details.add_row(
            "Campaign ID",
            campaign.campaign_id,
        )
        details.add_row(
            "Completed trials",
            str(campaign.total_trials),
        )
        details.add_row(
            "Fully evaluated",
            (f"{campaign.complete_trials}/{campaign.total_trials}"),
        )
        details.add_row(
            "Qualified trials",
            (f"{campaign.passed_trials}/{campaign.total_trials}"),
        )
        details.add_row(
            "Qualification rate",
            f"{campaign.qualification_rate:.1%}",
        )
        details.add_row(
            "Mean decisions",
            f"{campaign.mean_decisions:.2f}",
        )
        details.add_row(
            "Mean observations",
            f"{campaign.mean_observations:.2f}",
        )
        details.add_row(
            "Mean investigation duration",
            f"{campaign.mean_investigation_duration_seconds:.2f}s",
        )

        details.add_row(
            "Mean evaluation duration",
            f"{campaign.mean_evaluation_duration_seconds:.2f}s",
        )
        details.add_row(
            "Campaign duration",
            f"{campaign.duration_seconds:.2f}s",
        )

        dimensions = Table(
            title="Aggregate evaluation results",
            expand=True,
        )

        dimensions.add_column("Dimension")
        dimensions.add_column(
            "Pass",
            justify="right",
            style="green",
        )
        dimensions.add_column(
            "Fail",
            justify="right",
            style="red",
        )
        dimensions.add_column(
            "Pending",
            justify="right",
            style="yellow",
        )
        dimensions.add_column(
            "Coverage",
            justify="right",
        )

        for dimension in EVALUATION_DIMENSIONS:
            summary = campaign.summarise_dimension(dimension)

            dimensions.add_row(
                dimension.replace("_", " ").title(),
                str(summary.passed),
                str(summary.failed),
                str(summary.not_evaluated),
                f"{summary.evaluation_coverage:.0%}",
            )

        qualification = self._qualification(
            passed=(
                campaign.total_trials > 0
                and campaign.passed_trials == campaign.total_trials
            ),
            has_failures=any(
                grade.status == "fail"
                for trial in campaign.trials
                for grade in trial.report.grades
            ),
        )

        self._console.print(
            Panel(
                Group(
                    details,
                    Text(""),
                    dimensions,
                    qualification,
                ),
                title="CAMPAIGN SUMMARY",
                border_style="cyan",
                width=self.width,
            )
        )

    def present_artifact_location(
        self,
        directory: Path,
    ) -> None:
        self._console.print(
            Panel(
                Text(str(directory)),
                title="EVALUATION ARTIFACTS",
                border_style="cyan",
                width=self.width,
            )
        )

    @staticmethod
    def _qualification(
        *,
        passed: bool,
        has_failures: bool,
    ) -> Text:
        if passed:
            return Text(
                "QUALIFICATION PASSED",
                style="bold green",
            )

        if has_failures:
            return Text(
                "QUALIFICATION FAILED",
                style="bold red",
            )

        return Text(
            "QUALIFICATION INCOMPLETE",
            style="bold yellow",
        )
