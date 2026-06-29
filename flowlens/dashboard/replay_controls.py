from __future__ import annotations

from typing import Any

from flowlens.schema.events import get_event_field


def _ef(event, field: str, default=""):
    return get_event_field(event, field, default)


def format_replay_state(state: dict[str, Any]) -> str:
    lines = [
        "## Replay State",
        "",
        f"**Session**: `{state.get('session_id', '')[:12]}...`",
        f"**Agent**: `{state.get('agent_id', '')}`",
        f"**Progress**: {state.get('current_index', -1) + 1} / {state.get('total_events', 0)} events ({state.get('progress', 0)*100:.0f}%)",
        f"**Current Event**: `{state.get('current_event_type', 'none')}`",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Visible Events | {state.get('visible_events', 0)} |",
        f"| Visible Spans | {state.get('visible_spans', 0)} |",
        f"| Active Span Depth | {state.get('active_span_depth', 0)} |",
        f"| Errors Seen | {state.get('error_count', 0)} |",
        f"| Tool Calls | {state.get('tool_call_count', 0)} |",
    ]
    return "\n".join(lines)


def get_replay_markdown(event: Any, index: int, total: int) -> str:
    if event is None:
        return "## No event selected\n\nPosition: start of session. Click **Step Forward** or drag the slider."

    event_type = event.event_type.value

    lines = [
        f"## Event [{index}/{total - 1}]: {event_type}",
        "",
        f"**Timestamp**: {event.timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}",
        f"**Span**: `{event.span_id[:12]}...`",
        f"**Agent**: `{event.agent_id or 'N/A'}`",
        "",
    ]

    if event_type == "reasoning":
        lines.append(f"**Content**:\n\n```\n{_ef(event, 'content', '')}\n```")
        phase = _ef(event, "phase", "")
        if phase:
            lines.append(f"\n**Phase**: {phase}")

    elif event_type == "tool_call":
        import json
        lines.append(f"**Tool**: `{_ef(event, 'tool_name', '')}`")
        lines.append(f"\n**Arguments**:\n\n```json\n{json.dumps(_ef(event, 'arguments', {}), indent=2)}\n```")

    elif event_type == "tool_result":
        status = "✅ Success" if _ef(event, "success", True) else "❌ Failure"
        dur_ms = _ef(event, "duration_ms", 0)
        dur = f" ({dur_ms:.0f}ms)" if dur_ms else ""
        lines.append(f"**Status**: {status}{dur}")
        import json
        result = _ef(event, "result", "")
        if isinstance(result, str) and len(result) > 500:
            result = result[:500] + "..."
        lines.append(f"\n**Result**:\n\n```\n{json.dumps(result, indent=2) if not isinstance(result, str) else result}\n```")

    elif event_type == "error":
        lines.append(f"**Error**: `{_ef(event, 'error_type', '')}`")
        lines.append(f"**Message**: {_ef(event, 'message', '')}")
        lines.append(f"**Severity**: {_ef(event, 'severity', 'error')}")

    elif event_type == "decision":
        import json
        lines.append(f"**Selected**: `{_ef(event, 'selected', '')}`")
        lines.append(f"**Confidence**: {_ef(event, 'confidence', 'N/A')}")
        lines.append(f"\n**Options**:\n\n```json\n{json.dumps(_ef(event, 'options', []), indent=2)}\n```")

    elif event_type == "llm_call":
        lines.append(f"**Model**: {_ef(event, 'model', '')} ({_ef(event, 'provider', '')})")
        prompt = _ef(event, "prompt", "")
        if len(prompt) > 500:
            prompt = prompt[:500] + "..."
        lines.append(f"\n**Prompt**:\n\n```\n{prompt}\n```")

    elif event_type == "llm_result":
        lines.append(f"**Tokens**: {_ef(event, 'prompt_tokens', '?')} → {_ef(event, 'completion_tokens', '?')}")
        dur_ms = _ef(event, "duration_ms", 0)
        lines.append(f"**Duration**: {dur_ms:.0f}ms")
        response = _ef(event, "response", "")
        if len(response) > 500:
            response = response[:500] + "..."
        lines.append(f"\n**Response**:\n\n```\n{response}\n```")

    elif event_type == "handoff":
        lines.append(f"**From**: `{_ef(event, 'from_agent', '')}` → **To**: `{_ef(event, 'to_agent', '')}`")
        reason = _ef(event, "reason", "")
        if reason:
            lines.append(f"**Reason**: {reason}")

    elif event_type == "user_input":
        lines.append(f"**Content**:\n\n```\n{_ef(event, 'content', '')}\n```")

    elif event_type == "agent_output":
        lines.append(f"**Content**:\n\n```\n{_ef(event, 'content', '')}\n```")

    elif event_type == "memory_read":
        lines.append(f"**Query**: {_ef(event, 'query', '')}")

    elif event_type == "memory_write":
        lines.append(f"**Key**: {_ef(event, 'memory_key', '')}")
        lines.append(f"**Tier**: {_ef(event, 'memory_tier', 'default')}")
        lines.append(f"**Importance**: {_ef(event, 'importance', 'N/A')}")

    elif event_type == "checkpoint":
        lines.append(f"**Step**: {_ef(event, 'step_index', '')}")

    return "\n".join(lines)
