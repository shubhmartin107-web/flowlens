from __future__ import annotations

from flowlens.analysis.diagnostics import DiagnosticsEngine
from flowlens.analysis.reliability import ReliabilityScorer
from flowlens.analysis.suggestions import SuggestionEngine
from flowlens.schema import Session, SessionMetadata, Span, SpanStatus
from flowlens.schema.events import (
    DecisionEvent,
    ErrorEvent,
    ReasoningEvent,
    ToolCallEvent,
    ToolResultEvent,
)


def _make_test_session():
    return Session(
        metadata=SessionMetadata(agent_id="test_agent", agent_type="react"),
    )


def _make_test_events():
    return [
        ReasoningEvent(span_id="s1", session_id="test", content="Think"),
        ToolCallEvent(span_id="s1", session_id="test", tool_name="search", arguments={"q": "test"}),
        ToolResultEvent(span_id="s1", session_id="test", tool_call_id="tc1",
                        result="data", success=True, duration_ms=50),
        ReasoningEvent(span_id="s1", session_id="test", content="Analyze"),
        ToolCallEvent(span_id="s2", session_id="test", tool_name="compute", arguments={"x": 1}),
        ToolResultEvent(span_id="s2", session_id="test", tool_call_id="tc2",
                        result=None, success=False, duration_ms=200),
        ErrorEvent(span_id="s2", session_id="test", error_type="RuntimeError",
                   message="Computation failed", severity="error"),
        ToolCallEvent(span_id="s2", session_id="test", tool_name="compute", arguments={"x": 1}),
        ToolResultEvent(span_id="s2", session_id="test", tool_call_id="tc3",
                        result="done", success=True, duration_ms=3000),
        DecisionEvent(span_id="s1", session_id="test",
                      options=[{"a": 1}, {"b": 2}], selected="a", confidence=0.3),
    ]


def _make_test_spans():
    spans = []
    for i in range(3):
        s = Span(
            span_id=f"s{i}",
            session_id="test",
            agent_id="test_agent",
            name=f"span_{i}",
            span_type="action" if i % 2 == 0 else "tool",
            status=SpanStatus.COMPLETED if i < 2 else SpanStatus.FAILED,
        )
        s.duration_ms = 100.0 * (i + 1)
        spans.append(s)
    return spans


class TestReliabilityScorer:
    def test_perfect_score(self):
        session = _make_test_session()
        events = [
            ReasoningEvent(span_id="s1", session_id="test", content="OK"),
            ToolCallEvent(span_id="s1", session_id="test",
                          tool_name="search", arguments={"q": "test"}),
            ToolResultEvent(span_id="s1", session_id="test", tool_call_id="tc1",
                            result="ok", success=True, duration_ms=100),
        ]
        spans = [Span(
            span_id="s1", session_id="test", agent_id="a",
            name="test", span_type="action",
            status=SpanStatus.COMPLETED,
        )]
        spans[0].duration_ms = 100

        scorer = ReliabilityScorer()
        score = scorer.compute(session, events, spans)
        assert score > 90  # near perfect

    def test_error_penalty(self):
        session = _make_test_session()
        events = _make_test_events()
        spans = _make_test_spans()

        scorer = ReliabilityScorer()
        score = scorer.compute(session, events, spans)
        assert score < 90  # penalties from errors and retries
        assert score > 0

    def test_score_label(self):
        assert ReliabilityScorer.get_score_label(95) == "Excellent"
        assert ReliabilityScorer.get_score_label(75) == "Good"
        assert ReliabilityScorer.get_score_label(55) == "Fair"
        assert ReliabilityScorer.get_score_label(35) == "Poor"
        assert ReliabilityScorer.get_score_label(15) == "Unreliable"

    def test_anomalies_empty(self):
        anomalies = ReliabilityScorer.get_anomalies([], [])
        assert anomalies == []

    def test_anomalies_with_data(self):
        events = _make_test_events()
        spans = _make_test_spans()
        anomalies = ReliabilityScorer.get_anomalies(events, spans, threshold=2.0)
        assert isinstance(anomalies, list)


class TestDiagnosticsEngine:
    def test_analyze_no_llm(self):
        session = _make_test_session()
        events = _make_test_events()
        spans = _make_test_spans()

        engine = DiagnosticsEngine()
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            engine.analyze(session, events, spans)
        )

        assert result["error_count"] >= 1
        assert result["tool_failure_rate"] > 0
        assert len(result["error_clusters"]) >= 1

    def test_error_clustering(self):
        events = [
            ErrorEvent(span_id="s1", session_id="test", error_type="ValueError",
                       message="bad value"),
            ErrorEvent(span_id="s2", session_id="test", error_type="ValueError",
                       message="another bad value"),
            ErrorEvent(span_id="s3", session_id="test", error_type="KeyError",
                       message="missing key"),
        ]

        engine = DiagnosticsEngine()
        clusters = engine._cluster_errors(events)
        assert len(clusters) == 2
        for c in clusters:
            if c["error_type"] == "ValueError":
                assert c["count"] == 2
            elif c["error_type"] == "KeyError":
                assert c["count"] == 1


class TestSuggestionEngine:
    def test_rule_based_suggestions(self):
        engine = SuggestionEngine()
        session = _make_test_session()
        events = _make_test_events()
        spans = _make_test_spans()

        analysis = {
            "error_count": 1,
            "tool_failure_rate": 0.5,
            "event_patterns": [
                {"type": "reasoning", "count": 2},
                {"type": "tool_call", "count": 3},
                {"type": "error", "count": 1},
            ],
            "error_clusters": [
                {"error_type": "RuntimeError", "count": 1, "examples": ["fail"]},
            ],
            "avg_decision_confidence": 0.3,
        }

        import asyncio
        suggestions = asyncio.get_event_loop().run_until_complete(
            engine.generate(session, events, spans, analysis)
        )

        assert len(suggestions) > 0
        assert any("title" in s for s in suggestions)
        assert any("priority" in s for s in suggestions)
