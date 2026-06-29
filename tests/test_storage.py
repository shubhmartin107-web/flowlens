from __future__ import annotations

import asyncio

from flowlens.schema import Session, SessionMetadata, Span
from flowlens.schema.events import ReasoningEvent as ReasoningEventCls
from flowlens.storage.sqlite import SQLiteStorage


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


class TestSQLiteStorage:
    def setup_method(self):
        self.storage = SQLiteStorage(db_path=":memory:")
        _run(self.storage.initialize())

    def test_save_and_get_session(self):
        session = Session(
            metadata=SessionMetadata(agent_id="agent1", agent_type="react"),
        )
        _run(self.storage.save_session(session))

        retrieved = _run(self.storage.get_session(session.session_id))
        assert retrieved is not None
        assert retrieved.metadata.agent_id == "agent1"

    def test_list_sessions(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        s2 = Session(metadata=SessionMetadata(agent_id="a2", agent_type="custom"))
        s3 = Session(metadata=SessionMetadata(agent_id="a3", agent_type="react"))

        _run(self.storage.save_session(s1))
        _run(self.storage.save_session(s2))
        _run(self.storage.save_session(s3))

        sessions = _run(self.storage.list_sessions())
        assert len(sessions) == 3

        filtered = _run(self.storage.list_sessions(agent_id="a1"))
        assert len(filtered) == 1
        assert filtered[0].agent_id == "a1"

    def test_save_and_get_spans(self):
        session = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        _run(self.storage.save_session(session))

        span = Span(
            trace_id=session.session_id,
            session_id=session.session_id,
            agent_id="a1",
            name="test_span",
            span_type="action",
        )
        _run(self.storage.save_span(span))

        retrieved = _run(self.storage.get_span(span.span_id))
        assert retrieved is not None
        assert retrieved.name == "test_span"

        spans = _run(self.storage.get_session_spans(session.session_id))
        assert len(spans) == 1

    def test_save_and_get_events(self):
        session = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        _run(self.storage.save_session(session))

        event = ReasoningEventCls(
            span_id="s1",
            session_id=session.session_id,
            agent_id="a1",
            content="test reasoning",
            phase="thinking",
        )
        _run(self.storage.save_event(event))

        events = _run(self.storage.get_session_events(session.session_id))
        assert len(events) == 1
        assert events[0].event_type.value == "reasoning"
        if isinstance(events[0], ReasoningEventCls):
            assert events[0].content == "test reasoning"
        else:
            assert "test reasoning" in str(events[0].data)

    def test_delete_session(self):
        session = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        _run(self.storage.save_session(session))

        deleted = _run(self.storage.delete_session(session.session_id))
        assert deleted is True

        retrieved = _run(self.storage.get_session(session.session_id))
        assert retrieved is None

    def test_update_session(self):
        session = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        _run(self.storage.save_session(session))

        session.error_count = 5
        _run(self.storage.update_session(session))

        retrieved = _run(self.storage.get_session(session.session_id))
        assert retrieved.error_count == 5

    def test_get_stats(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        s2 = Session(metadata=SessionMetadata(agent_id="a2", agent_type="custom"))
        _run(self.storage.save_session(s1))
        _run(self.storage.save_session(s2))

        _run(self.storage.save_event(ReasoningEventCls(
            span_id="s1", session_id=s1.session_id, content="test",
        )))

        stats = _run(self.storage.get_stats())
        assert stats["total_sessions"] == 2
        assert stats["total_events"] == 1

    def test_list_sessions_with_tags(self):
        s1 = Session(
            metadata=SessionMetadata(agent_id="a1", agent_type="react"),
            tags=["demo", "healthy"],
        )
        s2 = Session(
            metadata=SessionMetadata(agent_id="a2", agent_type="custom"),
            tags=["production", "failing"],
        )
        _run(self.storage.save_session(s1))
        _run(self.storage.save_session(s2))

        tagged = _run(self.storage.list_sessions(tags=["demo"]))
        assert len(tagged) == 1
        assert tagged[0].agent_id == "a1"

        tagged2 = _run(self.storage.list_sessions(tags=["production"]))
        assert len(tagged2) == 1
        assert tagged2[0].agent_id == "a2"

        s3 = Session(
            metadata=SessionMetadata(agent_id="both", agent_type="hybrid"),
            tags=["demo", "production"],
        )
        _run(self.storage.save_session(s3))

        both = _run(self.storage.list_sessions(tags=["demo", "production"]))
        assert len(both) == 3

    def test_list_sessions_with_search(self):
        s1 = Session(
            metadata=SessionMetadata(agent_id="alice-agent", agent_type="react"),
        )
        s2 = Session(
            metadata=SessionMetadata(agent_id="bob-agent", agent_type="custom"),
        )
        _run(self.storage.save_session(s1))
        _run(self.storage.save_session(s2))

        results = _run(self.storage.list_sessions(search="alice"))
        assert len(results) == 1
        assert results[0].agent_id == "alice-agent"

        results = _run(self.storage.list_sessions(search="bob"))
        assert len(results) == 1

        results = _run(self.storage.list_sessions(search="nonexistent"))
        assert len(results) == 0

    def test_search_events(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        _run(self.storage.save_session(s1))

        e1 = ReasoningEventCls(
            span_id="s1", session_id=s1.session_id, content="Hello world",
        )
        e2 = ReasoningEventCls(
            span_id="s1", session_id=s1.session_id, content="Goodbye moon",
        )
        _run(self.storage.save_event(e1))
        _run(self.storage.save_event(e2))

        results = _run(self.storage.search_events("Hello"))
        assert len(results) == 1
        assert results[0].event_id == e1.event_id

        results = _run(self.storage.search_events("moon"))
        assert len(results) == 1
        assert results[0].event_id == e2.event_id

        results = _run(self.storage.search_events("xyz"))
        assert len(results) == 0

    def test_count_sessions_with_tags_and_search(self):
        s1 = Session(
            metadata=SessionMetadata(agent_id="test-agent", agent_type="react"),
            tags=["demo"],
        )
        s2 = Session(
            metadata=SessionMetadata(agent_id="other", agent_type="custom"),
            tags=["demo"],
        )
        _run(self.storage.save_session(s1))
        _run(self.storage.save_session(s2))

        count = _run(self.storage.count_sessions(tags=["demo"]))
        assert count == 2

        count = _run(self.storage.count_sessions(tags=["demo"], search="test-agent"))
        assert count == 1
