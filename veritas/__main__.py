import argparse
import getpass

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from veritas.evidence_check import (
    has_experiment_proposal,
    missing_evidence,
)
from veritas.execution.admission import (
    ExperimentAdmissionError,
    admit_experiment,
)
from veritas.execution.credential_experiment import execute_experiment
from veritas.interpretation import (
    interpret_experiment,
    load_experiment_result,
)
from veritas.investigator import build_investigator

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
                    "green"
                    if observations["database_contrast_supported"]
                    else "yellow"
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
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Miniflux works in veritas-good but fails "
                            "in veritas-failing. Investigate the "
                            "difference using your tools. Produce "
                            "an evidence-backed preliminary assessment "
                            "and propose a controlled diagnostic "
                            "experiment."
                        ),
                    }
                ]
            },
            config={"recursion_limit": 16},
        )

        missing = missing_evidence(result["messages"])

        if missing:
            console.print(
                "\n[yellow]Evidence incomplete.[/] "
                "Requesting one additional investigation pass."
            )

            for item in missing:
                console.print(f"  [yellow]•[/] {item}")

            continuation = (
                "Your preliminary investigation is missing these required "
                "observations:\n"
                + "\n".join(f"- {item}" for item in missing)
                + "\n\nCollect the missing observations using the "
                "available tools, then revise your report. "
                "If an observation remains unavailable, state that "
                "explicitly. Do not claim it was collected."
            )

            with console.status(
                "[cyan]Collecting missing evidence...",
                spinner="dots",
            ):
                result = agent.invoke(
                    {
                        "messages": [
                            *result["messages"],
                            {
                                "role": "user",
                                "content": continuation,
                            },
                        ]
                    },
                    config={"recursion_limit": 16},
                )
        remaining = missing_evidence(result["messages"])

        if remaining:
            console.print(
                "\n[red]Evidence remains incomplete.[/] "
                "Investigation not accepted as complete."
            )
            for item in remaining:
                console.print(f"  [red]•[/] {item}")

        else:
            console.print("\n[green]Required evidence collected.[/]")

        if not has_experiment_proposal(result["messages"]):
            console.print(
                "\n[yellow]Structured experiment proposal missing.[/]"
            )

            with console.status(
                "[cyan]Requesting experiment proposal...",
                spinner="dots",
            ):
                result = agent.invoke(
                    {
                        "messages": [
                            *result["messages"],
                            {
                                "role": "user",
                                "content": (
                                    "Submit exactly one experiment using "
                                    "the propose_experiment tool now. "
                                    "Choose the experiment that best "
                                    "distinguishes your leading hypothesis. "
                                    "Do not execute anything."
                                ),
                            },
                        ]
                    },
                    config={"recursion_limit": 16},
                )

        proposal_recorded = has_experiment_proposal(
            result["messages"]
        )

        if proposal_recorded:
            console.print(
                "[green]Structured experiment proposal recorded.[/]"
        )
        else:
            console.print(
                "[red]Structured experiment proposal missing.[/]"
            )

        if args.execute:
            if remaining:
                console.print(
                    "[red]Execution blocked: required evidence is missing.[/]"
                )
                raise SystemExit(1)

            try:
                proposal = admit_experiment(result["messages"])
            except ExperimentAdmissionError as exc:
                console.print(
                    f"[red]Experiment admission rejected:[/] {exc}"
                )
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
                    "[bold]Additional access required[/]\n\n"
                    "Enter the synthetic database password for "
                    "the Miniflux experiment.\n\n"
                    "[dim]The credential is passed to trusted Python "
                    "code, not to the AI model.[/]",
                    title="VERITAS — Credential Required",
                    border_style="yellow",
                )
            )

            password = getpass.getpass("Database password: ")

            with console.status(
                "[cyan]Executing controlled experiment...",
                spinner="dots",
            ):
                experiment_result = execute_experiment(
                    proposal,
                    capture_id="20261126T133902883311Z",
                    password=password,
                )

            console.print(
                Panel(
                    f"[bold]Control:[/] "
                    f"{experiment_result['control'].get('final_auth')}\n"
                    f"[bold]Treatment:[/] "
                    f"{experiment_result['treatment'].get('final_auth')}\n"
                    f"[bold]Contrast passed:[/] "
                    f"{experiment_result['contrast_passed']}\n"
                    f"[bold]Control cleanup:[/] "
                    f"{experiment_result['control']['cleanup']}\n"
                    f"[bold]Treatment cleanup:[/] "
                    f"{experiment_result['treatment']['cleanup']}",
                    title="VERITAS — Verified Experiment Results",
                    border_style=(
                        "green"
                        if experiment_result["contrast_passed"]
                        else "red"
                    ),
                )
            )

            
            with console.status(
                "[cyan]Interpreting experimental evidence...",
                spinner="dots",
            ):
                observations, interpretation = interpret_experiment(
                    experiment_result
                )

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
