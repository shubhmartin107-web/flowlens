from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from flowlens.schema import Session, Span, SpanEvent, TraceTree
from flowlens.schema.events import EventType


@dataclass
class ReplayState:
    session: Optional[Session] = None
    trace_tree: TraceTree = field(default_factory=TraceTree)
    events: list[SpanEvent] = field(default_factory=list)
    current_index: int = -1
    visible_events: list[SpanEvent] = field(default_factory=list)
    visible_spans: dict[str, Span] = field(default_factory=dict)
    active_span_stack: list[str] = field(default_factory=list)
    current_span_id: Optional[str] = None
    checkpoint_data: dict[str, Any] = field(default_factory=dict)
    error_count: int = 0
    tool_call_count: int = 0

    @property
    def is_at_start(self) -> bool:
        return self.current_index < 0

    @property
    def is_at_end(self) -> bool:
        return self.current_index >= len(self.events) - 1

    @property
    def progress(self) -> float:
        if not self.events:
            return 0.0
        return (self.current_index + 1) / len(self.events)

    def get_current_event(self) -> Optional[SpanEvent]:
        if 0 <= self.current_index < len(self.events):
            return self.events[self.current_index]
        return None

    def get_visible_events_since(self, start_index: int) -> list[SpanEvent]:
        return self.visible_events[start_index:]

    def count_by_type(self, event_type: EventType) -> int:
        return sum(1 for e in self.visible_events if e.event_type == event_type)


@dataclass
class StateDiff:
    added_events: list[SpanEvent] = field(default_factory=list)
    added_spans: list[Span] = field(default_factory=list)
    closed_spans: list[Span] = field(default_factory=list)
    new_errors: list[SpanEvent] = field(default_factory=list)
    new_decisions: list[SpanEvent] = field(default_factory=list)
    event_count_delta: int = 0
    error_count_delta: int = 0

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added_events
            or self.added_spans
            or self.closed_spans
        )
