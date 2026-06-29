from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from flowlens.integrations.claude import ClaudeIntegration
from flowlens.recorder import SessionRecorder
from flowlens.schema.events import EventType

try:
    import anthropic  # noqa: F401
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False


class TestClaudeIntegration:
    def test_get_name(self):
        integration = ClaudeIntegration()
        assert integration.get_name() == "claude"

    def test_instrument(self):
        integration = ClaudeIntegration()
        with SessionRecorder("test-agent") as sr:
            result = integration.instrument(sr)
            assert result is integration

    def test_instrument_no_sdk(self):
        with patch("flowlens.integrations.claude.CLAUDE_AVAILABLE", False):
            integration = ClaudeIntegration()
            with SessionRecorder("test-agent") as sr:
                result = integration.instrument(sr)
                assert result is None

    def test_wrap_client(self):
        integration = ClaudeIntegration()
        with SessionRecorder("test-agent") as sr:
            integration.instrument(sr)

            client = MagicMock()
            result = integration.wrap_client(client)
            assert result is client
            assert client.messages.create is not None

    @pytest.mark.skip(reason="Requires anthropic.Message type for full test")
    def test_trace_create(self):
        pass

    def test_uninstrument(self):
        integration = ClaudeIntegration()
        client = MagicMock()
        original = client.messages.create

        with SessionRecorder("test-agent") as sr:
            integration.instrument(sr)
            integration.wrap_client(client)
            assert client.messages.create is not original

        integration.uninstrument()
        assert client.messages.create is original

    def test_uninstrument_no_client(self):
        integration = ClaudeIntegration()
        integration.uninstrument()

    def test_record_tool_result(self):
        integration = ClaudeIntegration()
        result = integration.record_tool_result("tc_1", "done")
        assert result == ""

        with SessionRecorder("test-agent") as sr:
            integration.instrument(sr)
            event_id = integration.record_tool_result("tc_1", "done")
            assert event_id != ""

    def test_format_messages(self):
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        result = ClaudeIntegration._format_messages(messages)
        assert "user: Hello" in result
        assert "assistant: Hi there!" in result

    def test_format_messages_with_content_blocks(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this data"},
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "some data"},
                ],
            }
        ]
        result = ClaudeIntegration._format_messages(messages)
        assert "Analyze this data" in result
        assert "Tool Result" in result

    def test_format_messages_tool_use(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Let me search"},
                    {"type": "tool_use", "name": "web_search", "input": {"q": "hello"}, "id": "tu_1"},
                ],
            }
        ]
        result = ClaudeIntegration._format_messages(messages)
        assert "Let me search" in result
        assert "Tool Use" in result

    def test_trace_create_no_recorder(self):
        integration = ClaudeIntegration()
        original_fn = MagicMock(return_value="response")
        result = integration._trace_create(original_fn, {"stream": False})
        assert result == "response"
        original_fn.assert_called_once_with(stream=False)

    def test_trace_create_with_recorder(self):
        pytest.importorskip("anthropic")
        integration = ClaudeIntegration()
        with SessionRecorder("test-agent") as sr:
            integration.instrument(sr)

            from anthropic.types import Message, Usage

            usage = Usage(input_tokens=10, output_tokens=20)
            response = MagicMock(spec=Message)
            response.content = []
            response.usage = usage

            original_fn = MagicMock(return_value=response)
            result = integration._trace_create(
                original_fn,
                {"model": "claude-3", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            )
            assert result is response

            events = [e for e in sr.emitted_events if e.event_type == EventType.LLM_CALL]
            assert len(events) == 1

            results = [e for e in sr.emitted_events if e.event_type == EventType.LLM_RESULT]
            assert len(results) == 1

    def test_trace_create_tool_use(self):
        pytest.importorskip("anthropic")
        integration = ClaudeIntegration()
        with SessionRecorder("test-agent") as sr:
            integration.instrument(sr)

            from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

            usage = Usage(input_tokens=15, output_tokens=40)
            response = MagicMock(spec=Message)
            response.content = [
                TextBlock(text="Let me search for that", citations=None, type="text"),
                ToolUseBlock(id="tu_1", name="web_search", input={"q": "python"}, type="tool_use", caller=None),
            ]
            response.usage = usage

            original_fn = MagicMock(return_value=response)
            integration._trace_create(
                original_fn,
                {"model": "claude-3", "messages": [{"role": "user", "content": "search"}], "stream": False},
            )

            from flowlens.schema.events import get_event_field
            tool_calls = [e for e in sr.emitted_events if e.event_type == EventType.TOOL_CALL]
            assert len(tool_calls) == 1
            assert get_event_field(tool_calls[0], "tool_name") == "web_search"
