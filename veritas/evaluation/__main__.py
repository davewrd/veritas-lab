import argparse
import sys
from time import perf_counter

from veritas.evaluation.persistence import (
    persist_evaluation,
    persist_evaluation_failure,
)
from veritas.evaluation.runner import run_evaluation
from veritas.evaluation.scenarios import SCENARIOS


def main() -> None:
    scenarios = {scenario.scenario_id: scenario for scenario in SCENARIOS}

    parser = argparse.ArgumentParser(
        description="Evaluate the VERITAS investigator",
    )

    parser.add_argument(
        "--scenario",
        required=True,
        choices=tuple(scenarios),
    )

    args = parser.parse_args()

    scenario = scenarios[args.scenario]

    print(f"Evaluating scenario: {scenario.scenario_id}")
    print("Running real AI investigation...\n")

    started = perf_counter()

    try:
        trial = run_evaluation(scenario)

    except (Exception, KeyboardInterrupt) as error:
        try:
            failure_path = persist_evaluation_failure(
                scenario=scenario,
                duration_seconds=perf_counter() - started,
                error=error,
            )

            print(f"Evaluation failure record: {failure_path}")

        except Exception as persistence_error:  # noqa: BLE001
            print(
                "Could not persist evaluation failure: "
                f"{type(persistence_error).__name__}",
                file=sys.stderr,
            )

        raise

    record_path = persist_evaluation(
        scenario=scenario,
        trial=trial,
    )

    print("Evaluation result")
    print("-" * 60)

    for check in trial.grade.checks:
        print(f"{check.status.upper():16} {check.name}")
        print(f"{'':16} {check.reason}")

    print("-" * 60)

    print(f"Assessed result: {'PASS' if trial.grade.passed else 'FAIL'}")

    print(f"Fully assessed: {trial.grade.fully_assessed}")

    print(f"Duration: {trial.duration_seconds:.2f}s")

    print("\nInvestigation observations")

    if trial.outcome.missing_evidence:
        print("Missing evidence:")

        for observation in trial.outcome.missing_evidence:
            print(f"  - {observation}")

    else:
        print("Missing evidence: none")

    print(f"\nEvaluation record: {record_path}")

    print(f"Authentication: {trial.outcome.authentication}")

    print(
        f"Additional evidence requested: {trial.outcome.requested_additional_evidence}"
    )

    print(f"Additional proposal requested: {trial.outcome.requested_proposal}")

    print(f"Experiment proposal recorded: {trial.outcome.proposal_recorded}")


if __name__ == "__main__":
    main()
