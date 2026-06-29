from __future__ import annotations

from typing import Any, Optional

from flowlens.schema import Span, SpanEvent
from flowlens.schema.events import EventType, get_event_field


def _ef(event: SpanEvent, field: str, default=""):
    return get_event_field(event, field, default)


def format_trace_tree(spans: list[Span]) -> list[dict[str, Any]]:
    roots = [s for s in spans if s.parent_span_id is None]
    span_children: dict[str, list[Span]] = {}
    for s in spans:
        pid = s.parent_span_id or ""
        if pid not in span_children:
            span_children[pid] = []
        span_children[pid].append(s)

    def build_tree(span: Span, depth: int = 0) -> dict[str, Any]:
        status_icon = {
            "completed": "✅",
            "failed": "❌",
            "running": "🔄",
            "created": "⏳",
            "cancelled": "🚫",
        }.get(span.status.value, "❓")

        dur = f"{span.duration_ms:.0f}ms" if span.duration_ms else ""
        name = f"{status_icon} {span.name} ({span.span_type}) {dur}"

        node = {
            "name": name.strip(),
            "span_id": span.span_id,
            "depth": depth,
            "status": span.status.value,
            "span_type": span.span_type,
            "duration_ms": span.duration_ms,
            "input": span.input,
            "output": span.output,
            "error": span.error,
            "children": [],
        }

        for child in span_children.get(span.span_id, []):
            node["children"].append(build_tree(child, depth + 1))

        return node

    return [build_tree(r) for r in roots]


def format_events_table(events: list[SpanEvent], max_events: int = 200) -> list[dict[str, Any]]:
    table = []
    for i, e in enumerate(events[:max_events]):
        row = {
            "index": i,
            "type": e.event_type.value,
            "timestamp": e.timestamp.strftime("%H:%M:%S.%f")[:-3],
            "span_id": e.span_id[:8],
            "summary": _event_summary(e),
            "details": _event_details(e),
        }
        table.append(row)
    return table


def _event_summary(event: SpanEvent) -> str:
    if event.event_type == EventType.REASONING:
        return _ef(event, "content", "")[:120]
    elif event.event_type == EventType.TOOL_CALL:
        return f"{_ef(event, 'tool_name', '')}({_truncate_dict(_ef(event, 'arguments', {}), 80)})"
    elif event.event_type == EventType.TOOL_RESULT:
        status = "✅" if _ef(event, "success", True) else "❌"
        dur = f" {_ef(event, 'duration_ms', 0):.0f}ms" if _ef(event, "duration_ms") else ""
        return f"{status} Call {str(_ef(event, 'tool_call_id', ''))[:8]}{dur}"
    elif event.event_type == EventType.ERROR:
        return f"{_ef(event, 'error_type', '')}: {_ef(event, 'message', '')[:120]}"
    elif event.event_type == EventType.DECISION:
        return f"Selected: {_ef(event, 'selected', '')} (conf: {_ef(event, 'confidence', 'N/A')})"
    elif event.event_type == EventType.LLM_CALL:
        return f"{_ef(event, 'provider', '')}/{_ef(event, 'model', '')} — {_ef(event, 'prompt', '')[:100]}..."
    elif event.event_type == EventType.LLM_RESULT:
        return f"tokens: {_ef(event, 'prompt_tokens', '?')}→{_ef(event, 'completion_tokens', '?')} ({_ef(event, 'duration_ms', 0):.0f}ms)"
    elif event.event_type == EventType.MEMORY_READ:
        q = _ef(event, "query", "") or _ef(event, "memory_key", "")
        return f"Query: {q[:120]}"
    elif event.event_type == EventType.MEMORY_WRITE:
        return f"Key: {_ef(event, 'memory_key', '')[:60]} (tier: {_ef(event, 'memory_tier', 'default')})"
    elif event.event_type == EventType.HANDOFF:
        return f"{_ef(event, 'from_agent', '')} → {_ef(event, 'to_agent', '')}"
    elif event.event_type == EventType.USER_INPUT:
        return _ef(event, "content", "")[:120]
    elif event.event_type == EventType.AGENT_OUTPUT:
        return _ef(event, "content", "")[:120]
    elif event.event_type == EventType.CHECKPOINT:
        return f"Step {_ef(event, 'step_index', '?')}"
    return str(_ef(event, "data", {}))[:120]


def _event_details(event: SpanEvent) -> str:
    if event.event_type == EventType.REASONING:
        return _ef(event, "content", "")
    elif event.event_type == EventType.TOOL_CALL:
        import json
        args = _ef(event, "arguments", {})
        return f"Tool: {_ef(event, 'tool_name', '')}\nArguments: {json.dumps(args, indent=2)}"
    elif event.event_type == EventType.TOOL_RESULT:
        import json
        result = _ef(event, "result", "")
        if isinstance(result, (dict, list)):
            result = json.dumps(result, indent=2)[:1000]
        return f"Success: {_ef(event, 'success', True)}\nResult: {result}\nDuration: {_ef(event, 'duration_ms', 0):.0f}ms"
    elif event.event_type == EventType.ERROR:
        tb = _ef(event, "traceback", "")
        err_type = _ef(event, "error_type", "")
        msg = _ef(event, "message", "")
        sev = _ef(event, "severity", "error")
        if tb:
            return f"Type: {err_type}\nMessage: {msg}\nSeverity: {sev}\n\nTraceback:\n{tb}"
        return f"Type: {err_type}\nMessage: {msg}"
    elif event.event_type == EventType.DECISION:
        import json
        opts = _ef(event, "options", [])
        return (
            f"Options: {json.dumps(opts, indent=2)}\n"
            f"Selected: {_ef(event, 'selected', '')}\n"
            f"Confidence: {_ef(event, 'confidence', '')}\n"
            f"Reasoning: {_ef(event, 'reasoning', '')}"
        )
    elif event.event_type == EventType.LLM_CALL:
        return f"Model: {_ef(event, 'model', '')}\nProvider: {_ef(event, 'provider', '')}\n\nPrompt:\n{_ef(event, 'prompt', '')[:2000]}"
    elif event.event_type == EventType.LLM_RESULT:
        return (
            f"Tokens: {_ef(event, 'prompt_tokens', '?')} in / "
            f"{_ef(event, 'completion_tokens', '?')} out\n"
            f"Duration: {_ef(event, 'duration_ms', 0):.0f}ms\n\n"
            f"Response:\n{_ef(event, 'response', '')[:2000]}"
        )
    elif event.event_type == EventType.MEMORY_READ:
        import json
        results = _ef(event, "results", "")
        return f"Query: {_ef(event, 'query', '')}\nKey: {_ef(event, 'memory_key', '')}\nResults: {json.dumps(results, indent=2)[:500]}"
    elif event.event_type == EventType.MEMORY_WRITE:
        return f"Key: {_ef(event, 'memory_key', '')}\nTier: {_ef(event, 'memory_tier', 'default')}\nImportance: {_ef(event, 'importance', 'N/A')}"
    elif event.event_type == EventType.HANDOFF:
        import json
        ctx = _ef(event, "context", {})
        return (
            f"From: {_ef(event, 'from_agent', '')}\n"
            f"To: {_ef(event, 'to_agent', '')}\n"
            f"Reason: {_ef(event, 'reason', '')}\n"
            f"Context: {json.dumps(ctx, indent=2)[:500]}"
        )
    elif event.event_type == EventType.CHECKPOINT:
        import json
        state = _ef(event, "state", {})
        return f"Step: {_ef(event, 'step_index', '')}\nState: {json.dumps(state, indent=2)}"
    return str(_ef(event, "data", {}))[:2000]


def _truncate_dict(d: dict, max_len: int) -> str:
    import json
    s = json.dumps(d)
    return s[:max_len] + "..." if len(s) > max_len else s


def get_stats_summary(events: list[SpanEvent]) -> dict[str, Any]:
    type_counts: dict[str, int] = {}
    error_count = 0
    tool_call_count = 0
    decision_count = 0

    for e in events:
        t = e.event_type.value
        type_counts[t] = type_counts.get(t, 0) + 1
        if e.event_type == EventType.ERROR:
            error_count += 1
        elif e.event_type == EventType.TOOL_CALL:
            tool_call_count += 1
        elif e.event_type == EventType.DECISION:
            decision_count += 1

    return {
        "total_events": len(events),
        "error_count": error_count,
        "tool_call_count": tool_call_count,
        "decision_count": decision_count,
        "unique_types": len(type_counts),
        "type_counts": type_counts,
    }
