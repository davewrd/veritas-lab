"""Command-line interface for the VERITAS investigator."""

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veritas",
        description="VERITAS - Autonomous Engineering Investigator",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    investigate = subparsers.add_parser(
        "investigate",
        help="Conduct a bounded operational investigation",
    )

    investigate.add_argument(
        "--environment",
        required=True,
        choices=("paperless-simulated",),
        help="Authorised investigation environment",
    )

    investigate.add_argument(
        "--question",
        required=True,
        help="Engineering question to investigate",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "investigate":
        from veritas.investigate import run_investigation

        return run_investigation(
            environment=args.environment,
            question=args.question,
        )

    return 0
