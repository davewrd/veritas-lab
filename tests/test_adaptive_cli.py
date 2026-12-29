"""Qualification of the adaptive CLI argument boundary."""

from unittest.mock import patch

import pytest

from veritas.cli import build_parser, main


def test_investigation_arguments():
    args = build_parser().parse_args(
        [
            "investigate",
            "--environment",
            "paperless-simulated",
            "--question",
            "Why are documents not being processed?",
        ]
    )

    assert args.command == "investigate"
    assert args.environment == "paperless-simulated"
    assert args.question == "Why are documents not being processed?"


def test_unknown_environment_is_rejected():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(
            [
                "investigate",
                "--environment",
                "unknown-environment",
                "--question",
                "Investigate the failure",
            ]
        )

    assert exc.value.code == 2


def test_question_is_required():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(
            [
                "investigate",
                "--environment",
                "paperless-simulated",
            ]
        )

    assert exc.value.code == 2


def test_help_is_available(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])

    assert exc.value.code == 0
    assert "investigate" in capsys.readouterr().out


@pytest.mark.parametrize("environment", ["paperless-simulated", "paperless-docker"])
def test_investigation_dispatch(environment):
    with patch(
        "veritas.investigate.run_investigation",
        return_value=0,
    ) as runner:
        result = main(
            [
                "investigate",
                "--environment",
                environment,
                "--question",
                "Investigate ingestion",
            ]
        )

    assert result == 0

    runner.assert_called_once_with(
        environment=environment,
        question="Investigate ingestion",
    )
