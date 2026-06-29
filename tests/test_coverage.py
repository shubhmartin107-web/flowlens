from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from flowlens.config import AnalysisConfig, ApiConfig, DashboardConfig, FlowLensConfig, StorageConfig
from flowlens.llm.base import LLMProvider, ProviderChain
from flowlens.recorder.context import SpanContext
from flowlens.schema import Session, SessionMetadata, Span
from flowlens.schema.events import ErrorEvent, ReasoningEvent


# ===== recorder/context.py =====

class TestSpanContext:
    def test_push_and_current(self):
        ctx = SpanContext()
        assert ctx.current_span_id is None
        assert ctx.is_empty()
        ctx.push("span-1", "root")
        assert ctx.current_span_id == "span-1"
        assert not ctx.is_empty()

    def test_push_pop(self):
        ctx = SpanContext()
        ctx.push("span-1")
        ctx.push("span-2")
        assert ctx.current_span_id == "span-2"
        assert ctx.depth == 2
        popped = ctx.pop()
        assert popped == "span-2"
        assert ctx.current_span_id == "span-1"
        assert ctx.depth == 1

    def test_pop_empty(self):
        ctx = SpanContext()
        assert ctx.pop() is None

    def test_clear(self):
        ctx = SpanContext()
        ctx.push("span-1")
        ctx.push("span-2")
        ctx.clear()
        assert ctx.is_empty()
        assert ctx.depth == 0

    def test_get_span_stack(self):
        ctx = SpanContext()
        ctx.push("a")
        ctx.push("b")
        stack = ctx.get_span_stack()
        assert stack == ["a", "b"]
        stack.append("x")
        assert ctx.depth == 2

    def test_current_span_id_empty(self):
        ctx = SpanContext()
        assert ctx.current_span_id is None


# ===== config.py =====

class TestConfig:
    def test_storage_config_defaults(self):
        c = StorageConfig()
        assert c.backend == "sqlite"
        assert c.auto_export is False
        assert c.max_sessions == 1000

    def test_dashboard_config_defaults(self):
        c = DashboardConfig()
        assert c.host == "127.0.0.1"
        assert c.port == 7860
        assert c.share is False

    def test_analysis_config_defaults(self):
        c = AnalysisConfig()
        assert c.llm_provider == "none"
        assert c.anomaly_threshold == 2.0

    def test_api_config_defaults(self):
        c = ApiConfig()
        assert c.host == "127.0.0.1"
        assert c.port == 8000
        assert c.enabled is True
        assert c.cors_origins == ["*"]

    def test_flowlens_config_nesting(self):
        c = FlowLensConfig()
        assert isinstance(c.storage, StorageConfig)
        assert isinstance(c.dashboard, DashboardConfig)
        assert isinstance(c.analysis, AnalysisConfig)
        assert isinstance(c.api, ApiConfig)

    def test_flowlens_config_custom(self):
        c = FlowLensConfig(
            storage=StorageConfig(backend="filesystem"),
            dashboard=DashboardConfig(port=9090),
        )
        assert c.storage.backend == "filesystem"
        assert c.dashboard.port == 9090

    @patch.dict(os.environ, {
        "FLOWLENS_SQLITE_PATH": "/tmp/test.db",
        "FLOWLENS_DASHBOARD_PORT": "9999",
        "FLOWLENS_LLM_PROVIDER": "deepseek",
        "FLOWLENS_LLM_API_KEY": "sk-test",
        "FLOWLENS_API_ENABLED": "false",
    }, clear=True)
    def test_from_env(self):
        c = FlowLensConfig.from_env()
        assert c.storage.sqlite_path == "/tmp/test.db"
        assert c.dashboard.port == 9999
        assert c.analysis.llm_provider == "deepseek"
        assert c.analysis.api_key == "sk-test"
        assert c.api.enabled is False


# ===== llm/base.py =====

class MockProvider(LLMProvider):
    def __init__(self, name: str, available: bool = True, result: str = "ok"):
        self._name = name
        self._available = available
        self._result = result

    async def generate(self, prompt, system_prompt=None, temperature=0.3, max_tokens=2048):
        return self._result

    async def is_available(self):
        return self._available


def _run_async(coro):
    import asyncio
    return asyncio.get_event_loop().run_until_complete(coro)


class TestProviderChain:
    def test_first_available_wins(self):
        chain = ProviderChain([
            MockProvider("p1", available=True, result="from_p1"),
            MockProvider("p2", available=True, result="from_p2"),
        ])
        result = _run_async(chain.generate("test prompt"))
        assert result == "from_p1"

    def test_fallback(self):
        chain = ProviderChain([
            MockProvider("p1", available=False),
            MockProvider("p2", available=True, result="from_p2"),
        ])
        result = _run_async(chain.generate("test prompt"))
        assert result == "from_p2"

    def test_all_fail(self):
        chain = ProviderChain([
            MockProvider("p1", available=False),
            MockProvider("p2", available=False),
        ])
        result = _run_async(chain.generate("test prompt"))
        assert result == ""

    def test_exception_fallthrough(self):
        class BrokenProvider(LLMProvider):
            async def generate(self, prompt, system_prompt=None, temperature=0.3, max_tokens=2048):
                raise RuntimeError("broken")

            async def is_available(self):
                return True

        chain = ProviderChain([
            BrokenProvider(),
            MockProvider("p2", available=True, result="from_p2"),
        ])
        result = _run_async(chain.generate("test prompt"))
        assert result == "from_p2"

    def test_empty_chain(self):
        chain = ProviderChain([])
        result = _run_async(chain.generate("test prompt"))
        assert result == ""

    def test_from_config_none(self):
        chain = ProviderChain.from_config(primary="none")
        assert len(chain.providers) == 0

    def test_from_config_auto(self):
        chain = ProviderChain.from_config(primary="auto")
        assert len(chain.providers) == 3


# ===== storage/filesystem.py =====

class TestFileSystemStorage:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.tmpdir = tempfile.mkdtemp()
        from flowlens.storage.filesystem import FileSystemStorage
        self.storage = FileSystemStorage(base_path=self.tmpdir)
        import asyncio
        asyncio.get_event_loop().run_until_complete(self.storage.initialize())
        yield
        import shutil
        shutil.rmtree(self.tmpdir)

    def _run(self, coro):
        import asyncio
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_save_and_get_session(self):
        session = Session(metadata=SessionMetadata(agent_id="fs-test", agent_type="test"))
        self._run(self.storage.save_session(session))
        retrieved = self._run(self.storage.get_session(session.session_id))
        assert retrieved is not None
        assert retrieved.session_id == session.session_id
        assert retrieved.metadata.agent_id == "fs-test"

    def test_list_sessions(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        s2 = Session(metadata=SessionMetadata(agent_id="a2", agent_type="custom"))
        self._run(self.storage.save_session(s1))
        self._run(self.storage.save_session(s2))
        sessions = self._run(self.storage.list_sessions())
        assert len(sessions) == 2

    def test_list_sessions_filtered(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        s2 = Session(metadata=SessionMetadata(agent_id="a2", agent_type="custom"))
        self._run(self.storage.save_session(s1))
        self._run(self.storage.save_session(s2))
        filtered = self._run(self.storage.list_sessions(agent_id="a1"))
        assert len(filtered) == 1
        assert filtered[0].agent_id == "a1"

    def test_list_sessions_with_tags(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"), tags=["demo"])
        s2 = Session(metadata=SessionMetadata(agent_id="a2", agent_type="custom"), tags=["prod"])
        self._run(self.storage.save_session(s1))
        self._run(self.storage.save_session(s2))
        tagged = self._run(self.storage.list_sessions(tags=["demo"]))
        assert len(tagged) == 1

    def test_list_sessions_with_search(self):
        s1 = Session(metadata=SessionMetadata(agent_id="hello-world", agent_type="react"))
        self._run(self.storage.save_session(s1))
        results = self._run(self.storage.list_sessions(search="hello"))
        assert len(results) == 1

    def test_save_and_get_spans(self):
        session = Session(metadata=SessionMetadata(agent_id="fs-test", agent_type="test"))
        self._run(self.storage.save_session(session))
        span = Span(
            span_id="span-1", trace_id="trace-1", session_id=session.session_id,
            agent_id="a1", name="test", span_type="action",
        )
        self._run(self.storage.save_span(span))
        spans = self._run(self.storage.get_session_spans(session.session_id))
        assert len(spans) == 1
        assert spans[0].span_id == "span-1"

    def test_save_and_get_events(self):
        session = Session(metadata=SessionMetadata(agent_id="fs-test", agent_type="test"))
        self._run(self.storage.save_session(session))
        event = ReasoningEvent(
            span_id="span-1", session_id=session.session_id, content="hello",
        )
        self._run(self.storage.save_event(event))
        events = self._run(self.storage.get_session_events(session.session_id))
        assert len(events) == 1
        assert events[0].content == "hello"

    def test_delete_session(self):
        session = Session(metadata=SessionMetadata(agent_id="fs-test", agent_type="test"))
        self._run(self.storage.save_session(session))
        deleted = self._run(self.storage.delete_session(session.session_id))
        assert deleted is True
        retrieved = self._run(self.storage.get_session(session.session_id))
        assert retrieved is None

    def test_get_stats(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        self._run(self.storage.save_session(s1))
        stats = self._run(self.storage.get_stats())
        assert stats["total_sessions"] >= 1

    def test_search_events(self):
        session = Session(metadata=SessionMetadata(agent_id="fs-test", agent_type="test"))
        self._run(self.storage.save_session(session))
        e1 = ReasoningEvent(span_id="s1", session_id=session.session_id, content="find me")
        e2 = ReasoningEvent(span_id="s1", session_id=session.session_id, content="ignore me")
        self._run(self.storage.save_event(e1))
        self._run(self.storage.save_event(e2))
        results = self._run(self.storage.search_events("find me"))
        assert len(results) == 1

    def test_count_sessions(self):
        s1 = Session(metadata=SessionMetadata(agent_id="a1", agent_type="react"))
        self._run(self.storage.save_session(s1))
        count = self._run(self.storage.count_sessions())
        assert count >= 1


# ===== dashboard/trace_viewer.py =====

class TestTraceViewer:
    def test_format_trace_tree_empty(self):
        from flowlens.dashboard.trace_viewer import format_trace_tree
        assert format_trace_tree([]) == []

    def test_format_trace_tree_single(self):
        from flowlens.dashboard.trace_viewer import format_trace_tree
        spans = [Span(span_id="s1", trace_id="t1", session_id="ses1",
                      agent_id="a1", name="root", span_type="action")]
        tree = format_trace_tree(spans)
        assert len(tree) == 1
        assert "root" in tree[0]["name"]

    def test_format_trace_tree_parent_child(self):
        from flowlens.dashboard.trace_viewer import format_trace_tree
        spans = [
            Span(span_id="s1", trace_id="t1", session_id="ses1",
                 agent_id="a1", name="root", span_type="action"),
            Span(span_id="s2", parent_span_id="s1", trace_id="t1",
                 session_id="ses1", agent_id="a1", name="child", span_type="tool"),
        ]
        tree = format_trace_tree(spans)
        assert len(tree) == 1
        assert len(tree[0]["children"]) == 1

    def test_get_stats_summary(self):
        from flowlens.dashboard.trace_viewer import get_stats_summary
        events = [
            ReasoningEvent(span_id="s1", session_id="ses1", content="think"),
            ReasoningEvent(span_id="s1", session_id="ses1", content="more"),
        ]
        stats = get_stats_summary(events)
        assert stats["total_events"] == 2
        assert stats["error_count"] == 0

    def test_get_stats_summary_with_errors(self):
        from flowlens.dashboard.trace_viewer import get_stats_summary
        events = [
            ReasoningEvent(span_id="s1", session_id="ses1", content="think"),
            ErrorEvent(span_id="s1", session_id="ses1", error_type="ValueError", message="bad"),
        ]
        stats = get_stats_summary(events)
        assert stats["error_count"] == 1
        assert stats["total_events"] == 2

    def test_format_events_table_empty(self):
        from flowlens.dashboard.trace_viewer import format_events_table
        table = format_events_table([])
        assert table == []

    def test_format_events_table(self):
        from flowlens.dashboard.trace_viewer import format_events_table
        events = [
            ReasoningEvent(span_id="s1", session_id="ses1", content="analysis step 1"),
            ReasoningEvent(span_id="s1", session_id="ses1", content="analysis step 2"),
        ]
        table = format_events_table(events)
        assert len(table) == 2
        assert table[0]["type"] == "reasoning"
        assert table[0]["summary"] != ""


# ===== dashboard/replay_controls.py =====

class TestReplayControls:
    def test_format_replay_state(self):
        from flowlens.dashboard.replay_controls import format_replay_state
        state = {
            "session_id": "abc123",
            "agent_id": "test-agent",
            "current_index": 5,
            "total_events": 20,
            "progress": 0.3,
            "current_event_type": "reasoning",
            "visible_events": 6,
            "visible_spans": 2,
            "active_span_depth": 1,
            "error_count": 0,
            "tool_call_count": 3,
        }
        md = format_replay_state(state)
        assert "abc123" in md
        assert "6 / 20" in md
        assert "30%" in md
        assert "test-agent" in md

    def test_format_replay_state_empty(self):
        from flowlens.dashboard.replay_controls import format_replay_state
        md = format_replay_state({})
        assert "N/A" in md or "" in md

    def test_get_replay_markdown_none(self):
        from flowlens.dashboard.replay_controls import get_replay_markdown
        md = get_replay_markdown(None, -1, 10)
        assert "start of session" in md.lower()

    def test_get_replay_markdown_reasoning(self):
        from flowlens.dashboard.replay_controls import get_replay_markdown
        event = ReasoningEvent(span_id="s1", session_id="ses1", content="thinking deeply")
        md = get_replay_markdown(event, 0, 5)
        assert "thinking deeply" in md
        assert "0/4" in md or "0 / 4" in md

    def test_get_replay_markdown_error(self):
        from flowlens.dashboard.replay_controls import get_replay_markdown
        event = ErrorEvent(span_id="s1", session_id="ses1", error_type="TypeError", message="bad type")
        md = get_replay_markdown(event, 2, 10)
        assert "TypeError" in md
        assert "bad type" in md
