from veritas.application import investigate


class FakeAgent:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def invoke(self, request, config=None):
        self.requests.append(request)
        return {"messages": next(self.responses)}


def test_complete_investigation_requires_no_continuation(monkeypatch):
    messages = ["initial", "complete"]

    monkeypatch.setattr(
        investigate,
        "missing_evidence",
        lambda history: [],
    )
    monkeypatch.setattr(
        investigate,
        "has_experiment_proposal",
        lambda history: True,
    )

    agent = FakeAgent([messages])

    outcome = investigate.run_investigation(agent)

    assert len(agent.requests) == 1
    assert outcome.messages == messages
    assert outcome.missing_evidence == []
    assert outcome.proposal_recorded is True
    assert outcome.requested_additional_evidence is False
    assert outcome.requested_proposal is False


def test_missing_evidence_requests_one_continuation(monkeypatch):
    def evidence(history):
        if history == ["first"]:
            return ["Application logs"]
        return []

    monkeypatch.setattr(investigate, "missing_evidence", evidence)
    monkeypatch.setattr(
        investigate,
        "has_experiment_proposal",
        lambda history: True,
    )

    agent = FakeAgent(
        [
            ["first"],
            ["first", "continuation", "complete"],
        ]
    )

    outcome = investigate.run_investigation(agent)

    assert len(agent.requests) == 2
    assert outcome.requested_additional_evidence is True
    assert outcome.missing_evidence == []

    continuation = agent.requests[1]["messages"][-1]
    assert "Application logs" in continuation["content"]


def test_final_evidence_is_rechecked_after_proposal(monkeypatch):
    monkeypatch.setattr(
        investigate,
        "missing_evidence",
        lambda history: (
            ["Authentication observation unavailable"]
            if history == ["initial", "after-proposal"]
            else []
        ),
    )

    monkeypatch.setattr(
        investigate,
        "has_experiment_proposal",
        lambda history: history == ["initial", "after-proposal"],
    )

    agent = FakeAgent(
        [
            ["initial"],
            ["initial", "after-proposal"],
        ]
    )

    outcome = investigate.run_investigation(agent)

    assert len(agent.requests) == 2
    assert outcome.requested_proposal is True
    assert outcome.proposal_recorded is True
    assert outcome.missing_evidence == ["Authentication observation unavailable"]
