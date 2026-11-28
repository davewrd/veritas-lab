from unittest.mock import Mock

from veritas.miniflux import investigator


def test_default_investigator_uses_live_diagnostic_tools(
    monkeypatch,
):
    model = Mock()
    create_agent = Mock()

    monkeypatch.setattr(
        investigator,
        "build_model",
        Mock(return_value=model),
    )
    monkeypatch.setattr(
        investigator,
        "create_agent",
        create_agent,
    )

    investigator.build_investigator()

    create_agent.assert_called_once_with(
        model=model,
        tools=[
            investigator.inspect_services,
            investigator.read_service_logs,
            investigator.check_database_authentication,
            investigator.propose_experiment,
        ],
        system_prompt=investigator.SYSTEM_PROMPT,
    )


def test_investigator_accepts_substituted_diagnostic_tools(
    monkeypatch,
):
    model = Mock()
    create_agent = Mock()
    simulated_tool = Mock()

    monkeypatch.setattr(
        investigator,
        "build_model",
        Mock(return_value=model),
    )
    monkeypatch.setattr(
        investigator,
        "create_agent",
        create_agent,
    )

    investigator.build_investigator(
        diagnostic_tools=[simulated_tool],
    )

    create_agent.assert_called_once_with(
        model=model,
        tools=[
            simulated_tool,
            investigator.propose_experiment,
        ],
        system_prompt=investigator.SYSTEM_PROMPT,
    )


def test_empty_diagnostic_tools_do_not_enable_live_tools(
    monkeypatch,
):
    monkeypatch.setattr(
        investigator,
        "build_model",
        Mock(),
    )

    create_agent = Mock()

    monkeypatch.setattr(
        investigator,
        "create_agent",
        create_agent,
    )

    investigator.build_investigator(
        diagnostic_tools=[],
    )

    assert create_agent.call_args.kwargs["tools"] == [
        investigator.propose_experiment,
    ]
