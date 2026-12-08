from langchain_core.messages import AIMessage, ToolMessage


def summarize_proposal_attempts(messages: list) -> dict:
    """Summarize proposal tool interactions without exposing arguments."""

    calls = []
    results = {}

    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                if call["name"] == "propose_experiment":
                    calls.append(call["id"])

        elif isinstance(message, ToolMessage):
            if message.tool_call_id in results:
                results[message.tool_call_id] = "duplicate"
            else:
                results[message.tool_call_id] = message.status

    successful = 0
    failed = 0
    missing = 0

    for call_id in calls:
        status = results.get(call_id)

        if status == "success":
            successful += 1
        elif status == "error":
            failed += 1
        else:
            missing += 1

    return {
        "attempts": len(calls),
        "successful": successful,
        "failed": failed,
        "missing_or_ambiguous": missing,
    }
