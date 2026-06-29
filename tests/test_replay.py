from __future__ import annotations

import asyncio

from flowlens.replay.engine import ReplayEngine
from flowlens.schema import Session, SessionMetadata, Span, SpanStatus
from flowlens.schema.events import (
    ErrorEvent,
    ReasoningEvent,
    SessionEndEvent,
    SessionStartEvent,
    SpanEndEvent,
    SpanStartEvent,
    ToolCallEvent,
    ToolResultEvent,
    _now,
)
from flowlens.storage.sqlite import SQLiteStorage


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


def _make_session_data(storage) -> str:
    session = Session(
        metadata=SessionMetadata(agent_id="test_agent", agent_type="test"),
    )
    session_id = session.session_id
    _run(storage.save_session(session))

    span_id = "span_root"
    span = Span(
        span_id=span_id,
        trace_id=session_id,
        session_id=session_id,
        agent_id="test_agent",
        name="session_root",
        span_type="root",
        status=SpanStatus.COMPLETED,
        start_time=_now(),
    )
    span.close()
    _run(storage.save_span(span))

    events_data = [
        SessionStartEvent(span_id="root", session_id=session_id, agent_id="test_agent"),
        ReasoningEvent(span_id=span_id, session_id=session_id, agent_id="test_agent",
                       content="Step 1: Think", phase="thinking"),
        ToolCallEvent(span_id=span_id, session_id=session_id, agent_id="test_agent",
                      tool_name="search", arguments={"q": "hello"}, tool_call_id="tc1"),
        ToolResultEvent(span_id=span_id, session_id=session_id, agent_id="test_agent",
                        tool_call_id="tc1", result={"data": "found"}, success=True, duration_ms=50.0),
        ReasoningEvent(span_id=span_id, session_id=session_id, agent_id="test_agent",
                       content="Step 2: Analyze", phase="analysis"),
        ErrorEvent(span_id=span_id, session_id=session_id, agent_id="test_agent",
                   error_type="ValueError", message="test error", severity="warning"),
        SpanEndEvent(span_id=span_id, session_id=session_id, agent_id="test_agent",
                     status="completed", duration_ms=100.0),
        SessionEndEvent(span_id="root", session_id=session_id, agent_id="test_agent",
                        status="completed", duration_ms=100.0),
    ]

    for event in events_data:
        _run(storage.save_event(event))

    return session_id


class TestReplayEngine:
    def setup_method(self):
        self.storage = SQLiteStorage(db_path=":memory:")
        _run(self.storage.initialize())
        self.session_id = _make_session_data(self.storage)
        self.engine = ReplayEngine(self.storage)

    def test_load_session(self):
        loaded = _run(self.engine.load_session(self.session_id))
        assert loaded is True
        summary = self.engine.get_state_summary()
        assert summary["total_events"] > 0
        assert summary["session_id"] == self.session_id

    def test_step_forward(self):
        _run(self.engine.load_session(self.session_id))
        diff = _run(self.engine.step_forward())
        assert diff.event_count_delta > 0
        assert len(diff.added_events) > 0
        assert self.engine.state.current_index >= 0

    def test_step_forward_backward(self):
        _run(self.engine.load_session(self.session_id))
        _run(self.engine.step_forward(3))
        assert self.engine.state.current_index == 2
        _run(self.engine.step_backward(1))
        assert self.engine.state.current_index == 1
        _run(self.engine.step_backward(2))
        assert self.engine.state.current_index == -1

    def test_seek(self):
        _run(self.engine.load_session(self.session_id))
        diff = _run(self.engine.seek(2))
        assert self.engine.state.current_index == 2
        assert diff.event_count_delta > 0
        _run(self.engine.seek(0))
        assert self.engine.state.current_index == 0

    def test_reset(self):
        _run(self.engine.load_session(self.session_id))
        _run(self.engine.step_forward(3))
        assert self.engine.state.current_index >= 0
        self.engine.reset()
        assert self.engine.state.current_index == -1
        assert len(self.engine.state.visible_events) == 0

    def test_get_span_tree(self):
        _run(self.engine.load_session(self.session_id))
        tree = self.engine.get_span_tree()
        assert len(tree) > 0
        assert "name" in tree[0]
        assert "children" in tree[0]

    def test_seek_to_percentage(self):
        _run(self.engine.load_session(self.session_id))
        total = self.engine.total_events
        _run(self.engine.seek_to_percentage(50))
        assert 0 <= self.engine.state.current_index < total

    def test_invalid_session(self):
        loaded = _run(self.engine.load_session("nonexistent"))
        assert loaded is False

    def test_replay_error_counts(self):
        _run(self.engine.load_session(self.session_id))
        _run(self.engine.seek(self.engine.total_events - 1))
        summary = self.engine.get_state_summary()
        assert summary["error_count"] >= 1

    def test_boundary_navigation(self):
        _run(self.engine.load_session(self.session_id))
        assert self.engine.state.is_at_start is True
        assert self.engine.state.is_at_end is False
        _run(self.engine.seek(self.engine.total_events - 1))
        assert self.engine.state.is_at_end is True
        diff = _run(self.engine.step_forward())
        assert diff.event_count_delta == 0
