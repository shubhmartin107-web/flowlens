from __future__ import annotations

from flowlens.recorder import SessionRecorder
from flowlens.schema import SessionStatus


class TestSessionRecorder:
    def test_recorder_context_manager(self):
        with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
            assert sr.session is not None
            assert sr.session.metadata.agent_id == "test_agent"
            assert sr._is_recording is True

        assert sr._is_recording is False
        assert sr.session.status == SessionStatus.COMPLETED.value

    def test_record_events(self):
        with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
            sr.record_reasoning("Thinking step 1", phase="analysis")
            tc_id = sr.record_tool_call("search", {"q": "hello"})
            sr.record_tool_result(tc_id, {"result": "data"}, success=True, duration_ms=50.0)
            sr.record_error("ValueError", "test error", severity="warning")
            sr.record_decision(
                options=[{"action": "a"}, {"action": "b"}],
                selected="a",
                confidence=0.8,
            )
            sr.record_user_input("Hello", source="user")
            sr.record_agent_output("Hi there", output_type="text")

        # Internal events: start(2: SessionStart+SpanStart) + stop(2: SpanEnd+SessionEnd) + _auto_checkpoint(1) = 5
        # User events: reasoning + tool_call + tool_result + error + decision + user_input + agent_output = 7
        # Total: 12
        assert sr.session.event_count == 12
        assert sr.session.tool_call_count == 1
        assert sr.session.error_count == 1

    def test_span_lifecycle(self):
        with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
            span_id = sr.start_span("test_action", "action", input_value={"key": "val"})
            assert span_id is not None
            assert sr.span_ctx.current_span_id == span_id

            sr.end_span(span_id)

            assert sr.span_ctx.current_span_id != span_id

    def test_recorder_error_handling(self):
        try:
            with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
                sr.record_reasoning("About to fail")
                raise RuntimeError("Simulated failure")
        except RuntimeError:
            pass

        assert sr.session.status == SessionStatus.FAILED.value
        assert sr.session.error_count == 1

    def test_llm_recording(self):
        with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
            sr.record_llm_call(
                model="deepseek-chat",
                provider="deepseek",
                prompt="What is AI?",
                temperature=0.7,
            )
            sr.record_llm_result(
                model="deepseek-chat",
                provider="deepseek",
                response="AI is...",
                prompt_tokens=10,
                completion_tokens=50,
                duration_ms=200.0,
            )

        # start(2) + llm_call + llm_result + stop(2) = 6
        assert sr.session.event_count == 6

    def test_handoff_recording(self):
        with SessionRecorder(agent_id="agent_a", agent_type="multi") as sr:
            sr.record_handoff(
                from_agent="agent_a",
                to_agent="agent_b",
                context={"task": "execute"},
                reason="task delegation",
            )

        assert sr.session.handoff_count == 1
        # start(2) + handoff + stop(2) = 5
        assert sr.session.event_count == 5

    def test_memory_recording(self):
        with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
            sr.record_memory_read(query="previous results")
            sr.record_memory_write(key="result_1", content="data", tier="working", importance=0.8)

        # start(2) + read + write + stop(2) = 6
        assert sr.session.event_count == 6

    def test_checkpoint_creation(self):
        with SessionRecorder(agent_id="test_agent", agent_type="test") as sr:
            for i in range(3):
                sr.record_reasoning(f"Step {i}")
                sr.create_checkpoint()

        # start(2) + 3*(reasoning + checkpoint) + stop(2) = 10
        assert sr.session.event_count == 10

    def test_recorder_imperative(self):
        sr = SessionRecorder(agent_id="test", agent_type="test")
        session_id = sr.start()
        assert session_id is not None

        sr.record_reasoning("Testing imperative mode")
        sr.stop()

        # start(2) + reasoning + stop(2) = 5
        assert sr.session.event_count == 5
        assert not sr._is_recording
