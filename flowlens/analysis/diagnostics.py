from __future__ import annotations

from typing import Any, Optional

from flowlens.llm.base import ProviderChain
from flowlens.schema import Session, Span, SpanEvent
from flowlens.schema.events import EventType, get_event_field

RCA_SYSTEM_PROMPT = """You are an expert AI agent debugging assistant. Analyze the agent trace below and identify the root cause of failures. Be specific and cite exact event indices, tool calls, or reasoning steps."""

RCA_USER_PROMPT = """Session: {session_summary}

Events ({event_count} total):
{events_text}

Errors ({error_count}):
{errors_text}

Spans:
{spans_text}

Task: Identify the root cause of the failure(s). Be specific about which event(s) caused the issue, what the agent should have done differently, and the chain of events that led to the failure."""


class DiagnosticsEngine:
    def __init__(self, llm_chain: Optional[ProviderChain] = None) -> None:
        self.llm_chain = llm_chain

    async def analyze(
        self,
        session: Session,
        events: list[SpanEvent],
        spans: list[Span],
    ) -> dict[str, Any]:
        event_summary = self._summarize_events(events)
        errors = [e for e in events if e.event_type == EventType.ERROR]
        error_summary = self._summarize_errors(errors)
        span_summary = self._summarize_spans(spans)

        result: dict[str, Any] = {
            "event_patterns": event_summary.get("patterns", []),
            "error_clusters": self._cluster_errors(errors),
            "error_count": len(errors),
            "tool_failure_rate": event_summary.get("tool_failure_rate", 0.0),
            "avg_decision_confidence": event_summary.get("avg_decision_confidence"),
            "llm_rca": "",
        }

        if self.llm_chain:
            events_text = self._format_events_for_llm(events, max_events=30)
            errors_text = self._format_errors_for_llm(errors)
            spans_text = self._format_spans_for_llm(spans, max_spans=20)
            session_summary = f"Agent: {session.metadata.agent_id}, Status: {session.status.value}, Duration: {session.duration_ms:.0f}ms" if session.duration_ms else f"Agent: {session.metadata.agent_id}, Status: {session.status.value}"

            llm_result = await self.llm_chain.generate(
                prompt=RCA_USER_PROMPT.format(
                    session_summary=session_summary,
                    event_count=len(events),
                    events_text=events_text,
                    error_count=len(errors),
                    errors_text=errors_text,
                    spans_text=spans_text,
                ),
                system_prompt=RCA_SYSTEM_PROMPT,
            )
            result["llm_rca"] = llm_result

        return result

    def _summarize_events(self, events: list[SpanEvent]) -> dict[str, Any]:
        type_counts: dict[str, int] = {}
        tool_calls = 0
        tool_failures = 0
        confidences: list[float] = []

        for e in events:
            t = e.event_type.value
            type_counts[t] = type_counts.get(t, 0) + 1
            if e.event_type == EventType.TOOL_CALL:
                tool_calls += 1
            if e.event_type == EventType.TOOL_RESULT and get_event_field(e, "success") is False:
                tool_failures += 1
            if e.event_type == EventType.DECISION:
                conf = get_event_field(e, "confidence")
                if conf is not None:
                    confidences.append(conf)

        return {
            "patterns": [{"type": t, "count": c} for t, c in sorted(type_counts.items(), key=lambda x: -x[1])],
            "tool_failure_rate": tool_failures / tool_calls if tool_calls > 0 else 0.0,
            "avg_decision_confidence": sum(confidences) / len(confidences) if confidences else None,
        }

    def _summarize_errors(self, errors: list[SpanEvent]) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "type": get_event_field(e, "error_type", "unknown"),
                "message": get_event_field(e, "message", ""),
                "severity": get_event_field(e, "severity", "error"),
            }
            for i, e in enumerate(errors)
        ]

    def _cluster_errors(self, errors: list[SpanEvent]) -> list[dict[str, Any]]:
        clusters: dict[str, dict[str, Any]] = {}
        for e in errors:
            etype = get_event_field(e, "error_type", "unknown")
            if etype not in clusters:
                clusters[etype] = {"error_type": etype, "count": 0, "examples": []}
            clusters[etype]["count"] += 1
            if len(clusters[etype]["examples"]) < 3:
                clusters[etype]["examples"].append(get_event_field(e, "message", ""))
        return list(clusters.values())

    def _summarize_spans(self, spans: list[Span]) -> list[dict[str, Any]]:
        return [
            {
                "name": s.name,
                "type": s.span_type,
                "status": s.status.value,
                "duration_ms": s.duration_ms,
                "error": s.error.get("message") if s.error else None,
            }
            for s in spans[:50]
        ]

    def _format_events_for_llm(self, events: list[SpanEvent], max_events: int = 30) -> str:
        lines = []
        for i, e in enumerate(events[:max_events]):
            t = e.event_type.value
            detail = ""
            if e.event_type == EventType.REASONING:
                detail = (get_event_field(e, "content", "")[:150])
            elif e.event_type == EventType.TOOL_CALL:
                detail = f"{get_event_field(e, 'tool_name', '')}({get_event_field(e, 'arguments', {})})"
            elif e.event_type == EventType.ERROR:
                detail = f"{get_event_field(e, 'error_type', '')}: {get_event_field(e, 'message', '')[:100]}"
            elif e.event_type == EventType.DECISION:
                detail = f"selected={get_event_field(e, 'selected')}, confidence={get_event_field(e, 'confidence')}"
            lines.append(f"  [{i}] {t}: {detail}")
        if len(events) > max_events:
            lines.append(f"  ... and {len(events) - max_events} more events")
        return "\n".join(lines)

    def _format_errors_for_llm(self, errors: list[SpanEvent]) -> str:
        if not errors:
            return "No errors"
        lines = []
        for i, e in enumerate(errors):
            lines.append(f"  [{i}] {get_event_field(e, 'error_type', '')}: {get_event_field(e, 'message', '')[:200]}")
        return "\n".join(lines)

    def _format_spans_for_llm(self, spans: list[Span], max_spans: int = 20) -> str:
        lines = []
        for s in spans[:max_spans]:
            status = s.status.value
            dur = f"{s.duration_ms:.0f}ms" if s.duration_ms else "N/A"
            lines.append(f"  {s.name} ({s.span_type}) [{status}] {dur}")
        return "\n".join(lines)
