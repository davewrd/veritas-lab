import argparse

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from veritas.application.investigate import run_investigation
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
from veritas.investigator import build_investigator
from veritas.proposal_daignostics import summarize_proposal_attempts

console = Console()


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
    args = parser.parse_args()

    if args.execute and args.interpret_run:
        parser.error("--execute and --interpret-run cannot be combined")

    if args.interpret_run:
        console.print(
            Panel.fit(
                "[bold bright_green]VERITAS LAB[/]\n"
                "[dim]Post-Experiment Interpretation[/]",
                border_style="green",
            )
        )

        stored_result = load_experiment_result(args.interpret_run)

        with console.status(
            "[cyan]Interpreting verified observations...",
            spinner="dots",
        ):
            observations, report = interpret_experiment(stored_result)

        console.print(
            Panel(
                f"[bold]Run:[/] {args.interpret_run}\n"
                "[bold]Scope:[/] Database authentication only\n"
                f"[bold]Contrast supported:[/] "
                f"{observations['database_contrast_supported']}\n"
                "[bold]Miniflux recovery verified:[/] No",
                title="VERITAS — Independent Experiment Assessment",
                border_style=(
                    "green" if observations["database_contrast_supported"] else "yellow"
                ),
            )
        )

        console.print(
            Panel(
                Markdown(report),
                title="VERITAS — AI Interpretation",
                border_style="cyan",
                padding=(1, 2),
            )
        )
        return

    if args.command != "investigate":
        return

    console.print(
        Panel.fit(
            "[bold bright_green]VERITAS LAB[/]\n"
            "[dim]Autonomous Environment Investigation[/]",
            border_style="green",
        )
    )

    console.print(
        "[cyan]Baseline[/]  veritas-good\n[cyan]Target[/]    veritas-failing\n"
    )

    agent = build_investigator()

    with console.status(
        "[cyan]Investigating environments...",
        spinner="dots",
    ) as status:
        outcome = run_investigation(agent)

        result = {"messages": outcome.messages}
        remaining = outcome.missing_evidence

        if outcome.requested_additional_evidence:
            console.print("[yellow]Additional evidence was requsted.[/]")

        if remaining:
            console.print("[red]Evidence remains incomplete.[/]")
            for item in remaining:
                console.print(f"  [red]•[/] {item}")

        else:
            console.print("[green]Required evidence collected.[/]")

        if outcome.requested_proposal:
            console.print("[yellow]Additional proposal submission was requested.[/]")

        if outcome.proposal_recorded:
            console.print("[green]Structured experiment proposal recorded.[/]")
        else:
            console.print("[red]Structured experiment proposal missing.[/]")

        diagnostics = summarize_proposal_attempts(outcome.messages)

        console.print(
            "[dim]Proposal attempts: "
            f"{diagnostics['attempts']} | "
            f"Successful: {diagnostics['successful']} | "
            f"Failed: {diagnostics['failed']} | "
            f"Missing/ambiguous: "
            f"{diagnostics['missing_or_ambiguous']}[/]"
        )

        console.print("\n[bold]Authentication observations[/]")

        for environment, observation in outcome.authentication.items():
            console.print(f"  {environment}: {observation}")

        if outcome.authentication_ready:
            console.print("[green]Live authentication contrast established.[/]")
        else:
            console.print("[yellow]Live authentication contrast unavailable.[/]")

        if args.execute:
            if remaining:
                console.print(
                    "[red]Execution blocked: required evidence is missing.[/]"
                )
                raise SystemExit(1)

            if not outcome.authentication_ready:
                console.print(
                    "[red]Execution blocked: live authentication "
                    "contrast has not been established.[/]"
                )
                raise SystemExit(1)

            try:
                proposal = admit_experiment(result["messages"])
            except ExperimentAdmissionError as exc:
                console.print(f"[red]Experiment admission rejected:[/] {exc}")
                raise SystemExit(1) from exc

            if proposal.kind != "reconcile_database_credential":
                console.print(
                    "[yellow]The selected experiment is not yet "
                    "supported by the trusted executor.[/]"
                )
                raise SystemExit(1)

            status.stop()

            console.print(
                Panel(
                    f"[bold]Selected experiment:[/] {proposal.kind}\n\n"
                    f"[bold]Hypothesis:[/] {proposal.hypothesis}\n\n"
                    "[dim]The trusted runner will create fresh "
                    "disposable Docker resources and will not modify "
                    "the original environments.[/]",
                    title="VERITAS — Experiment Admission",
                    border_style="cyan",
                )
            )

            console.print(
                Panel(
                    "[bold]Resolving configured application identity[/]\n\n"
                    "VERITAS will use the existing Miniflux database "
                    "configuration through its trusted local resolver.\n\n"
                    "[dim]The credential will not be supplied to "
                    "the AI model or displayed in the terminal.[/]",
                    title="VERITAS — Identity Resolution",
                    border_style="cyan",
                )
            )

            identity = resolve_miniflux_identity()

            console.print("[cyan]Capturing fresh source database state...[/]")

            capture = capture_failing_state(identity)
            capture_id = capture["run_id"]

            console.print(
                f"[green]Source state captured.[/]\n[dim]Capture ID: {capture_id}[/]"
            )

            if resolve_miniflux_identity() != identity:
                raise RuntimeError("Application configuration changed after capture")

            console.print(
                "[green]Configured identity resolved.[/]\n"
                f"[dim]Source: {identity.source_project} / miniflux[/]\n"
                f"[dim]Database: {identity.database}[/]\n"
                "[dim]Credential: protected[/]"
            )

            with console.status(
                "[cyan]Executing controlled experiment...",
                spinner="dots",
            ):
                experiment_result = execute_experiment(
                    proposal,
                    capture_id=capture_id,
                    password=identity.password,
                    source_app_container_id=identity.source_container_id,
                )

            
            console.print(
                Panel(
                    f"[bold]Control authentication:[/] "
                    f"{experiment_result['control'].get('final_auth', 'unknown')}\n"
                    f"[bold]Treatment authentication:[/] "
                    f"{experiment_result['treatment'].get('final_auth', 'unknown')}\n"
                    f"[bold]Database contrast passed:[/] "
                    f"{experiment_result['contrast_passed']}\n"
                    f"[bold]Control application:[/] "
                    f"{experiment_result['control'].get('application_readiness', 'not_tested')}\n"
                    f"[bold]Treatment application:[/] "
                    f"{experiment_result['treatment'].get('application_readiness', 'not_tested')}\n"
                    f"[bold]Application recovery verified:[/] "
                    f"{experiment_result.get('application_recovery_passed', False)}\n"
                    f"[bold]Control cleanup:[/] "
                    f"{experiment_result['control']['cleanup']}\n"
                    f"[bold]Treatment cleanup:[/] "
                    f"{experiment_result['treatment']['cleanup']}",
                    title="VERITAS — Verified Experiment Results",
                    border_style=(
                        "green"
                        if experiment_result.get("application_recovery_passed", False)
                        else "red"
                    ),
                )
            )


            with console.status(
                "[cyan]Interpreting experimental evidence...",
                spinner="dots",
            ):
                observations, interpretation = interpret_experiment(experiment_result)

            console.print(
                Panel(
                    Markdown(interpretation),
                    title="VERITAS — Post-Experiment AI Interpretation",
                    border_style="cyan",
                    padding=(1, 2),
                )
            )

            if not observations["database_contrast_supported"]:
                console.print(
                    "[red]The independent verifier did not establish "
                    "the required database contrast.[/]"
                )
                raise SystemExit(1)

        activity = Table(
            title="Investgation Activity",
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

        for message in result["messages"]:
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
                failed = message.status == "error"

                activity.add_row(
                    str(step),
                    message.name or "unknown",
                    environment,
                    "[red]ERROR[/]" if failed else "[green]Returned[/]",
                )

        console.print(activity)
        console.print()

        if final_answer:
            console.print(
                Panel(
                    Markdown(final_answer),
                    title="Investigation Report",
                    border_style="cyan",
                    padding=(1, 2),
                )
            )
        else:
            console.print("[yellow]No final investigation report produced.[/]")

        if args.execute:
            console.print(
                f"\n[dim]Tool results: {step} | "
                "Database experiment completed; "
                "application recovery not yet verified.[/]"
            )
        else:
            console.print(
                f"\n[dim]Tool results: {step} | "
                "Evidence is preliminary; no experiment executed.[/]"
            )


if __name__ == "__main__":
    main()
