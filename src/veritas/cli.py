"""Command-line interface for the VERITAS investigator."""

import argparse
from collections.abc import Sequence


def _positive_int(value: str) -> int:
    number = int(value)

    if number < 1:
        raise argparse.ArgumentTypeError("Value must be a positive integer")

    return number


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
        choices=("paperless-simulated", "paperless-docker"),
        help="Authorised investigation environment",
    )

    investigate.add_argument(
        "--question",
        required=True,
        help="Engineering question to investigate",
    )

    evaluate = subparsers.add_parser(
        "evaluate",
        help="Evaluate autonomous investigation behaviour",
    )

    evaluate.add_argument(
        "--suite",
        required=True,
        choices=("paperless", "paperless-docker"),
        help="Evaluation dataset",
    )

    evaluate.add_argument(
        "--case",
        help="Execute a specific evaluation case",
    )

    evaluate.add_argument(
        "--trials",
        type=_positive_int,
        default=1,
        help="Number of independent trials per case",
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

    if args.command == "evaluate":
        from veritas.evaluate import run_evaluation

        return run_evaluation(
            suite=args.suite,
            case_id=args.case,
            trials_per_case=args.trials,
        )

    return 0
