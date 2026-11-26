import argparse

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from veritas.evidence_check import (
    has_experiment_proposal,
    missing_evidence,
)
from veritas.investigator import build_investigator

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(prog="veritas")
    parser.add_argument("command", choices=["investigate"])
    args = parser.parse_args()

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
    ):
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

        console.print(
            f"\n[dim]Tool results: {step} | "
            "Evidence is preliminary; no experiment executed.[/]"
        )


if __name__ == "__main__":
    main()
