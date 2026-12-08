import argparse

from langchain_core.messages import AIMessage, ToolMessage
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from veritas.execution.admission import (
    ExperimentAdmissionError,
    admit_experiment,
)
from veritas.execution.credential_experiment import execute_experiment
from veritas.execution.miniflux_identity import (
    resolve_miniflux_identity,
)
from veritas.execution.miniflux_lab import capture_failing_state
from veritas.interpretation import (
    interpret_experiment,
    load_experiment_result,
)
from veritas.miniflux.investigate import run_investigation
from veritas.miniflux.investigator import build_investigator
from veritas.presentation.agent_activity import AgentActivityHandler
from veritas.presentation.terminal import TerminalPresenter
from veritas.proposal_daignostics import summarize_proposal_attempts

terminal = TerminalPresenter()
console = terminal.console


def main() -> None:
    parser = argparse.ArgumentParser(prog="veritas")
    parser.add_argument("command", choices=["investigate"])
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute an admitted experiment in a disposable lab",
    )
    parser.add_argument(
        "--interpret-run",
        metavar="RUN_ID",
        help="Interpret a previoulsy recorded experiment without executing it",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display detailed investigation diagnostics",
    )
    args = parser.parse_args()

    if args.execute and args.interpret_run:
        parser.error("--execute and --interpret-run cannot be combined")

    if args.interpret_run:
        terminal.banner("Post-Experiment Interpretation")

        stored_result = load_experiment_result(args.interpret_run)

        terminal.section("Verification")
        terminal.experiment_assessment(stored_result)

        terminal.section("Model activity")

        with terminal.operation(
            "Generating structured interpretation",
            "Structured interpretation generated",
        ):
            _, report = interpret_experiment(stored_result)

        terminal.interpretation(report)
        return

    if args.command != "investigate":
        return

    terminal.banner()

    terminal.section("Investigation")
    terminal.detail("Baseline", "veritas-good")
    terminal.detail("Target", "veritas-failing")

    agent = build_investigator()
    activity_handler = AgentActivityHandler(terminal)

    with console.status(
        "[cyan]Investigating environments...",
        spinner="dots",
    ) as status:
        outcome = run_investigation(
            agent,
            callbacks=[activity_handler],
        )

        status.stop()

        terminal.completed("Investigation completed")

        terminal.section("Investigation outcome")

        result = {"messages": outcome.messages}

        remaining = outcome.missing_evidence

        if outcome.requested_additional_evidence:
            terminal.warning("Additional evidence was requested")

        if remaining:
            terminal.warning("Required evidence remains incomplete")
            for item in remaining:
                terminal.detail("Missing", item)
        else:
            terminal.completed("Required evidence collected")

        if outcome.requested_proposal:
            terminal.warning("Additional proposal submission was requested")

        if outcome.proposal_recorded:
            terminal.completed("Structured experiment proposal recorded")
        else:
            terminal.warning("Structured experiment proposal missing")

        if args.verbose:
            diagnostics = summarize_proposal_attempts(outcome.messages)

            terminal.detail(
                "Proposal attempts",
                f"{diagnostics['attempts']} | "
                f"Successful: {diagnostics['successful']} | "
                f"Failed: {diagnostics['failed']} | "
                f"Missing/ambiguous: {diagnostics['missing_or_ambiguous']}",
            )

        for environment, observation in outcome.authentication.items():
            terminal.detail(environment, observation)

        if outcome.authentication_ready:
            terminal.completed("Live authentication contrast established")
        else:
            terminal.warning("Live authentication contrast unavailable")

        if not args.execute and outcome.proposal_recorded:
            try:
                proposed_experiment = admit_experiment(
                    outcome.messages,
                )
            except ExperimentAdmissionError:
                terminal.warning(
                    "Recorded proposal could not be validated",
                )
            else:
                terminal.experiment_proposal(proposed_experiment)

        if args.execute:
            if remaining:
                terminal.render(
                    "[red]Execution blocked: required evidence is missing.[/]"
                )
                raise SystemExit(1)

            if not outcome.authentication_ready:
                terminal.render(
                    "[red]Execution blocked: live authentication "
                    "contrast has not been established.[/]"
                )
                raise SystemExit(1)

            try:
                proposal = admit_experiment(result["messages"])
            except ExperimentAdmissionError as exc:
                terminal.render(f"[red]Experiment admission rejected:[/] {exc}")
                raise SystemExit(1) from exc

            if proposal.kind != "reconcile_database_credential":
                terminal.render(
                    "[yellow]The selected experiment is not yet "
                    "supported by the trusted executor.[/]"
                )
                raise SystemExit(1)

            terminal.section("Experiment admission")
            terminal.completed("Experiment admitted")

            terminal.detail("Experiment", proposal.kind)
            terminal.detail("Hypothesis", proposal.hypothesis)
            terminal.detail(
                "Execution scope",
                "Disposable environments only",
            )

            terminal.pending("Resolving configured application identity")

            identity = resolve_miniflux_identity()

            terminal.completed("Application identity resolved")
            terminal.detail("Credential", "Protected")

            terminal.section("Controlled experiment")
            terminal.pending("Capturing fresh source database state")

            capture = capture_failing_state(identity)
            capture_id = capture["run_id"]

            terminal.completed("Source database state captured")
            terminal.detail("Capture ID", capture_id)

            if resolve_miniflux_identity() != identity:
                raise RuntimeError("Application configuration changed after capture")

            terminal.completed("Application configuration revalidated")
            terminal.detail("Source", f"{identity.source_project} / miniflux")
            terminal.detail("Database", identity.database)

            with terminal.operation(
                "Executing controlled experiment",
                "Controlled experiment execution returned",
            ):
                experiment_result = execute_experiment(
                    proposal,
                    capture_id=capture_id,
                    password=identity.password,
                    source_app_container_id=identity.source_container_id,
                    progress=terminal.experiment_progress,
                )

            terminal.section("Verification")
            terminal.experiment_assessment(experiment_result)

            terminal.section("Model activity")

            with terminal.operation(
                "Generating structured interpretation",
                "Structured interpretation generated",
            ):
                observations, interpretation = interpret_experiment(
                    experiment_result,
                )

            terminal.interpretation(interpretation)

            if not observations["database_contrast_supported"]:
                terminal.render(
                    "[red]The independent verifier did not establish "
                    "the required database contrast.[/]"
                )
                raise SystemExit(1)

        if args.verbose:
            terminal.section("Detailed diagnostics")

            activity = Table(
                title="Investigation Activity",
                show_header=True,
                header_style="bold cyan",
            )
            activity.add_column("Step", justify="right")
            activity.add_column("Tool")
            activity.add_column("Environment")
            activity.add_column("Result")

            calls = {}
            step = 0
            final_answer = ""

            for message in outcome.messages:
                if isinstance(message, AIMessage):
                    if message.tool_calls:
                        for call in message.tool_calls:
                            calls[call["id"]] = call
                    elif message.text.strip():
                        final_answer = str(message.text)

                elif isinstance(message, ToolMessage):
                    step += 1
                    call = calls.get(message.tool_call_id, {})
                    environment = call.get("args", {}).get("environment", "-")

                    if environment not in (
                        "veritas-good",
                        "veritas-failing",
                        "-",
                    ):
                        environment = "Unrecognised"

                    failed = message.status == "error"

                    activity.add_row(
                        str(step),
                        message.name or "unknown",
                        environment,
                        "[red]ERROR[/]" if failed else "[green]Returned[/]",
                    )

            terminal.render(activity)
            console.print()

            if final_answer:
                terminal.render(
                    Panel(
                        Markdown(final_answer),
                        title="Preliminary Investigation Report",
                        border_style="cyan",
                        padding=(1, 2),
                    )
                )
            else:
                terminal.warning("No final investigation report produced")

        if not args.execute:
            terminal.warning("Evidence is preliminary; no experiment executed")

        if not args.verbose:
            terminal.render(
                "\n[dim]Use --verbose for detailed investigation diagnostics.[/]"
            )


if __name__ == "__main__":
    main()
