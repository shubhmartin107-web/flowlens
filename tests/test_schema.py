from __future__ import annotations

from datetime import datetime, timezone

from flowlens.schema import (
    EventType,
    Session,
    SessionMetadata,
    SessionStatus,
    Span,
    SpanStatus,
    TraceTree,
    deserialize_event,
)
from flowlens.schema.events import (
    ErrorEvent,
    ReasoningEvent,
    SpanEndEvent,
    SpanStartEvent,
    ToolCallEvent,
    ToolResultEvent,
)


class TestEventModels:
    def test_reasoning_event(self):
        event = ReasoningEvent(
            span_id="s1",
            session_id="sess1",
            agent_id="agent1",
            content="Thinking about the problem",
            phase="analysis",
        )
        assert event.event_type == EventType.REASONING
        assert event.content == "Thinking about the problem"
        assert event.phase == "analysis"
        assert event.event_id is not None

    def test_tool_call_event(self):
        event = ToolCallEvent(
            span_id="s1",
            session_id="sess1",
            agent_id="agent1",
            tool_name="search",
            arguments={"q": "hello"},
        )
        assert event.event_type == EventType.TOOL_CALL
        assert event.tool_name == "search"
        assert event.arguments == {"q": "hello"}

    def test_tool_result_event(self):
        event = ToolResultEvent(
            span_id="s1",
            session_id="sess1",
            tool_call_id="tc1",
            result={"data": "value"},
            success=True,
            duration_ms=150.0,
        )
        assert event.event_type == EventType.TOOL_RESULT
        assert event.tool_call_id == "tc1"
        assert event.success is True
        assert event.duration_ms == 150.0

    def test_error_event(self):
        event = ErrorEvent(
            span_id="s1",
            session_id="sess1",
            agent_id="agent1",
            error_type="ValueError",
            message="Something went wrong",
            severity="critical",
        )
        assert event.event_type == EventType.ERROR
        assert event.error_type == "ValueError"
        assert event.message == "Something went wrong"
        assert event.severity == "critical"

    def test_deserialize_event(self):
        original = ReasoningEvent(
            span_id="s1",
            session_id="sess1",
            content="test",
        )
        data = original.model_dump(mode="json")
        restored = deserialize_event(data)
        assert restored.event_type == EventType.REASONING
        assert isinstance(restored, ReasoningEvent)
        assert restored.content == "test"

    def test_deserialize_from_storage(self):
        data = {
            "event_id": "e1",
            "event_type": "reasoning",
            "timestamp": "2024-01-01T00:00:00+00:00",
            "span_id": "s1",
            "session_id": "sess1",
            "content": "stored content",
            "phase": "thinking",
        }
        restored = deserialize_event(data)
        assert isinstance(restored, ReasoningEvent)
        assert restored.content == "stored content"
        assert restored.phase == "thinking"

    def test_span_start_end_events(self):
        start = SpanStartEvent(
            span_id="s1",
            session_id="sess1",
            span_name="test_span",
            span_type="action",
            trace_id="t1",
        )
        assert start.event_type == EventType.SPAN_START
        assert start.span_name == "test_span"

        end = SpanEndEvent(
            span_id="s1",
            session_id="sess1",
            status="completed",
            duration_ms=100.0,
        )
        assert end.event_type == EventType.SPAN_END
        assert end.status == "completed"


class TestSessionModel:
    def test_session_creation(self):
        session = Session(
            metadata=SessionMetadata(agent_id="agent1", agent_type="react"),
            status=SessionStatus.RUNNING,
        )
        assert session.session_id is not None
        assert session.metadata.agent_id == "agent1"
        assert session.status == SessionStatus.RUNNING
        assert session.event_count == 0
        assert session.error_count == 0

    def test_session_close(self):
        session = Session(
            metadata=SessionMetadata(agent_id="agent1", agent_type="react"),
        )
        session.close(SessionStatus.COMPLETED)
        assert session.status == SessionStatus.COMPLETED
        assert session.end_time is not None
        assert session.duration_ms is not None and session.duration_ms >= 0

    def test_session_reliability_validation(self):
        session = Session(
            metadata=SessionMetadata(agent_id="agent1", agent_type="react"),
        )
        session.reliability_score = 85.0
        assert session.reliability_score == 85.0

    def test_session_invalid_reliability(self):
        import pytest
        session = Session(
            metadata=SessionMetadata(agent_id="agent1", agent_type="react"),
        )
        with pytest.raises(ValueError):
            session.reliability_score = 150.0


class TestSpanModel:
    def test_span_creation(self):
        span = Span(
            trace_id="t1",
            session_id="s1",
            agent_id="agent1",
            name="test_span",
            span_type="action",
        )
        assert span.span_id is not None
        assert span.status == SpanStatus.CREATED
        assert span.child_count == 0

    def test_span_close(self):
        span = Span(
            trace_id="t1",
            session_id="s1",
            agent_id="agent1",
            name="test",
            span_type="tool",
        )
        span.close(SpanStatus.COMPLETED)
        assert span.status == SpanStatus.COMPLETED
        assert span.end_time is not None
        assert span.duration_ms is not None and span.duration_ms >= 0


class TestTraceTree:
    def test_tree_operations(self):
        tree = TraceTree(session_id="s1")

        root = Span(
            span_id="root",
            trace_id="t1",
            session_id="s1",
            agent_id="a1",
            name="root",
            span_type="root",
        )
        child = Span(
            span_id="child",
            parent_span_id="root",
            trace_id="t1",
            session_id="s1",
            agent_id="a1",
            name="child",
            span_type="action",
        )

        tree.add_span(root)
        tree.add_span(child)

        assert len(tree.root_spans) == 1
        assert tree.root_spans[0].span_id == "root"

        retrieved = tree.get_span("child")
        assert retrieved is not None
        assert retrieved.name == "child"

        children = tree.get_children("root")
        assert len(children) == 1
        assert children[0].span_id == "child"

        path = tree.get_path_to_root("child")
        assert len(path) == 2
        assert path[0].span_id == "child"
        assert path[1].span_id == "root"

        assert tree.get_depth("root") == 1
        assert tree.get_depth("child") == 2
