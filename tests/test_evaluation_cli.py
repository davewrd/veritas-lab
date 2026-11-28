import sys
from unittest.mock import Mock

import pytest

from veritas.evaluation import __main__ as cli


def test_cli_persists_and_reraises_execution_failure(
    monkeypatch,
    tmp_path,
):
    error = TimeoutError("Synthetic timeout")

    run = Mock(side_effect=error)

    persist = Mock(
        return_value=tmp_path / "failure.json",
    )

    monkeypatch.setattr(cli, "run_evaluation", run)

    monkeypatch.setattr(
        cli,
        "persist_evaluation_failure",
        persist,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluation", "--scenario", "healthy"],
    )

    with pytest.raises(TimeoutError) as caught:
        cli.main()

    assert caught.value is error

    persist.assert_called_once()

    arguments = persist.call_args.kwargs

    assert arguments["scenario"].scenario_id == "healthy"
    assert arguments["error"] is error
    assert arguments["duration_seconds"] >= 0
