from __future__ import annotations

from typing import Any, Optional

from flowlens.replay.state import ReplayState, StateDiff
from flowlens.schema import Session, Span, SpanEvent, SpanStatus, TraceTree
from flowlens.schema.events import (
    CheckpointEvent,
    ErrorEvent,
    EventType,
    SpanEndEvent,
    SpanStartEvent,
)
from flowlens.storage.base import StorageBackend


class ReplayEngine:
    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage
        self.state = ReplayState()
        self._loaded = False

    async def load_session(self, session_id: str) -> bool:
        session = await self.storage.get_session(session_id)
        if not session:
            return False

        events = await self.storage.get_session_events(session_id)
        spans = await self.storage.get_session_spans(session_id)

        trace_tree = TraceTree(session_id=session_id)
        for span in spans:
            trace_tree.add_span(span)

        self.state = ReplayState(
            session=session,
            trace_tree=trace_tree,
            events=events,
            current_index=-1,
        )
        self._loaded = True
        return True

    def reset(self) -> None:
        self.state.current_index = -1
        self.state.visible_events = []
        self.state.visible_spans = {}
        self.state.active_span_stack = []
        self.state.current_span_id = None
        self.state.checkpoint_data = {}
        self.state.error_count = 0
        self.state.tool_call_count = 0

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def total_events(self) -> int:
        return len(self.state.events)

    async def step_forward(self, steps: int = 1) -> StateDiff:
        if not self._loaded:
            return StateDiff()
        if self.state.is_at_end:
            return StateDiff()

        diff = StateDiff()
        for _ in range(steps):
            if self.state.is_at_end:
                break
            self.state.current_index += 1
            event = self.state.events[self.state.current_index]
            self._apply_event(event, diff)

        return diff

    async def step_backward(self, steps: int = 1) -> StateDiff:
        if not self._loaded:
            return StateDiff()
        if self.state.is_at_start:
            return StateDiff()

        diff = StateDiff()
        for _ in range(steps):
            if self.state.is_at_start:
                break
            self._unapply_event(self.state.events[self.state.current_index])
            self.state.current_index -= 1

        return diff

    async def seek(self, target_index: int) -> StateDiff:
        if not self._loaded:
            return StateDiff()

        target_index = max(-1, min(target_index, len(self.state.events) - 1))

        if target_index == self.state.current_index:
            return StateDiff()

        if target_index < self.state.current_index:
            self.reset()

        diff = StateDiff()
        while self.state.current_index < target_index:
            self.state.current_index += 1
            event = self.state.events[self.state.current_index]
            self._apply_event(event, diff)

        return diff

    async def seek_to_percentage(self, percentage: float) -> StateDiff:
        if not self._loaded or not self.state.events:
            return StateDiff()
        target = int((percentage / 100.0) * len(self.state.events)) - 1
        return await self.seek(target)

    def get_state_summary(self) -> dict[str, Any]:
        event = self.state.get_current_event()
        return {
            "session_id": self.state.session.session_id if self.state.session else "",
            "agent_id": self.state.session.metadata.agent_id if self.state.session else "",
            "current_index": self.state.current_index,
            "total_events": len(self.state.events),
            "progress": self.state.progress,
            "visible_events": len(self.state.visible_events),
            "visible_spans": len(self.state.visible_spans),
            "active_span_depth": len(self.state.active_span_stack),
            "error_count": self.state.error_count,
            "tool_call_count": self.state.tool_call_count,
            "current_event_type": event.event_type.value if event else None,
            "current_span_id": self.state.current_span_id,
            "is_at_start": self.state.is_at_start,
            "is_at_end": self.state.is_at_end,
        }

    def get_span_tree(self) -> list[dict[str, Any]]:
        roots = []
        for span in self.state.trace_tree.root_spans:
            roots.append(self._span_to_dict(span))
        return roots

    def get_span_path(self, span_id: str) -> list[Span]:
        return self.state.trace_tree.get_path_to_root(span_id)

    # -- Internal apply/unapply logic --

    def _apply_event(self, event: SpanEvent, diff: StateDiff) -> None:
        self.state.visible_events.append(event)
        diff.added_events.append(event)
        diff.event_count_delta += 1

        if event.event_type == EventType.SPAN_START:
            self.state.active_span_stack.append(event.span_id)
            self.state.current_span_id = event.span_id
            self.state.visible_spans[event.span_id] = True

            span = self.state.trace_tree.get_span(event.span_id)
            if span:
                diff.added_spans.append(span)

        elif event.event_type == EventType.SPAN_END:
            if self.state.active_span_stack:
                self.state.active_span_stack.pop()
            self.state.current_span_id = (
                self.state.active_span_stack[-1]
                if self.state.active_span_stack
                else None
            )

            span = self.state.trace_tree.get_span(event.span_id)
            if span:
                diff.closed_spans.append(span)

        elif event.event_type == EventType.ERROR:
            self.state.error_count += 1
            diff.error_count_delta += 1
            diff.new_errors.append(event)

        elif event.event_type == EventType.DECISION:
            diff.new_decisions.append(event)

        elif event.event_type == EventType.TOOL_CALL:
            self.state.tool_call_count += 1

        elif event.event_type == EventType.CHECKPOINT:
            if isinstance(event, CheckpointEvent):
                self.state.checkpoint_data = event.state

    def _unapply_event(self, event: SpanEvent) -> None:
        if self.state.visible_events:
            self.state.visible_events.pop()

        if event.event_type == EventType.SPAN_START:
            self.state.visible_spans.pop(event.span_id, None)
            if self.state.active_span_stack and self.state.active_span_stack[-1] == event.span_id:
                self.state.active_span_stack.pop()
        elif event.event_type == EventType.SPAN_END:
            self.state.active_span_stack.append(event.span_id)
            self.state.current_span_id = event.span_id
        elif event.event_type == EventType.ERROR:
            self.state.error_count -= 1
        elif event.event_type == EventType.TOOL_CALL:
            self.state.tool_call_count -= 1

    def _span_to_dict(self, span: Span) -> dict[str, Any]:
        children = self.state.trace_tree.get_children(span.span_id)
        return {
            "span_id": span.span_id,
            "name": span.name,
            "span_type": span.span_type,
            "status": span.status.value,
            "start_time": span.start_time.isoformat(),
            "end_time": span.end_time.isoformat() if span.end_time else None,
            "duration_ms": span.duration_ms,
            "input": span.input,
            "output": span.output,
            "error": span.error,
            "children": [self._span_to_dict(c) for c in children],
        }
