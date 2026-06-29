from __future__ import annotations

import time
from typing import Any, Optional

from flowlens.integrations.base import FlowLensIntegration
from flowlens.recorder import SessionRecorder

try:
    import anthropic
    from anthropic.types import Message, ToolUseBlock, TextBlock

    CLAUDE_AVAILABLE = True
except ImportError:
    CLAUDE_AVAILABLE = False
    Message = Any
    ToolUseBlock = Any
    TextBlock = Any


class ClaudeIntegration(FlowLensIntegration):
    """Auto-instruments an Anthropic Claude client to emit FlowLens trace events."""

    def __init__(self) -> None:
        self._recorder: Optional[SessionRecorder] = None
        self._original_create = None
        self._wrapped_client = None

    def get_name(self) -> str:
        return "claude"

    def instrument(self, recorder: SessionRecorder) -> Any:
        self._recorder = recorder
        if not CLAUDE_AVAILABLE:
            return None
        return self

    def wrap_client(self, client: anthropic.Anthropic) -> anthropic.Anthropic:
        """Wrap an Anthropic client to automatically record trace events."""
        if not CLAUDE_AVAILABLE:
            return client

        self._wrapped_client = client
        original_create = client.messages.create
        self._original_create = original_create

        integration = self

        def traced_create(*args, **kwargs):
            return integration._trace_create(original_create, kwargs)

        client.messages.create = traced_create

        if hasattr(client, "async"):
            try:
                async_client = getattr(client, "async", None)
                if async_client is not None:
                    original_async_create = async_client.messages.create

                    integration = self

                    async def traced_async_create(*args, **kwargs):
                        return await integration._trace_create_async(original_async_create, kwargs)

                    async_client.messages.create = traced_async_create
            except Exception:
                pass

        return client

    def _trace_create(self, original_fn, kwargs: dict):
        recorder = self._recorder
        if recorder is None:
            return original_fn(**kwargs)

        stream = kwargs.get("stream", False)
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])

        prompt_text = self._format_messages(messages)
        system = kwargs.get("system", "")

        last_msg = messages[-1] if messages else {}
        tool_results = []
        if isinstance(last_msg, dict):
            for block in last_msg.get("content", []):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_results.append(block)

        recorder.record_llm_call(
            provider="claude",
            model=model,
            prompt=prompt_text,
            system_prompt=str(system) if system else None,
            temperature=kwargs.get("temperature"),
            max_tokens=kwargs.get("max_tokens"),
        )

        for tr in tool_results:
            recorder.record_tool_result(
                tool_call_id=tr.get("tool_use_id", ""),
                result=str(tr.get("content", "")),
                success=True,
            )

        start_time = time.time()
        response = original_fn(**kwargs)
        duration_ms = (time.time() - start_time) * 1000

        if stream:
            return response

        self._record_response(recorder, response, model, duration_ms)
        return response

    async def _trace_create_async(self, original_fn, kwargs: dict):
        recorder = self._recorder
        if recorder is None:
            return await original_fn(**kwargs)

        stream = kwargs.get("stream", False)
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])

        prompt_text = self._format_messages(messages)
        system = kwargs.get("system", "")

        last_msg = messages[-1] if messages else {}
        tool_results = []
        if isinstance(last_msg, dict):
            for block in last_msg.get("content", []):
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    tool_results.append(block)

        recorder.record_llm_call(
            provider="claude",
            model=model,
            prompt=prompt_text,
            system_prompt=str(system) if system else None,
            temperature=kwargs.get("temperature"),
            max_tokens=kwargs.get("max_tokens"),
        )

        for tr in tool_results:
            recorder.record_tool_result(
                tool_call_id=tr.get("tool_use_id", ""),
                result=str(tr.get("content", "")),
                success=True,
            )

        start_time = time.time()
        response = await original_fn(**kwargs)
        duration_ms = (time.time() - start_time) * 1000

        if stream:
            return response

        self._record_response(recorder, response, model, duration_ms)
        return response

    def _record_response(self, recorder, response, model: str, duration_ms: float):
        if not isinstance(response, Message):
            return

        prompt_tokens = response.usage.input_tokens if response.usage else 0
        completion_tokens = response.usage.output_tokens if response.usage else 0

        response_text = ""
        for block in response.content:
            if isinstance(block, TextBlock):
                response_text += block.text

        recorder.record_llm_result(
            model=model,
            provider="claude",
            response=response_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_ms=duration_ms,
        )

        for block in response.content:
            if isinstance(block, ToolUseBlock):
                recorder.record_tool_call(
                    tool_name=block.name,
                    arguments=block.input if isinstance(block.input, dict) else {"value": str(block.input)},
                    tool_call_id=block.id,
                )

    def record_tool_result(self, tool_call_id: str, result: str, success: bool = True) -> str:
        """Record the result of a tool call that was previously traced."""
        if self._recorder:
            return self._recorder.record_tool_result(
                tool_call_id=tool_call_id,
                result=result,
                success=success,
            )
        return ""

    def uninstrument(self) -> None:
        if self._wrapped_client is not None and self._original_create is not None:
            self._wrapped_client.messages.create = self._original_create
        self._recorder = None
        self._wrapped_client = None
        self._original_create = None

    @staticmethod
    def _format_messages(messages: list) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "user") if isinstance(msg, dict) else getattr(msg, "role", "user")
            content = msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")

            if isinstance(content, list):
                text_parts = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") in ("text",):
                            text_parts.append(block.get("text", ""))
                        elif block.get("type") == "tool_result":
                            content_str = block.get("content", "")
                            if isinstance(content_str, list):
                                content_str = " ".join(
                                    c.get("text", "") if isinstance(c, dict) else str(c) for c in content_str
                                )
                            text_parts.append(f"[Tool Result: {str(content_str)[:200]}]")
                        elif block.get("type") == "tool_use":
                            text_parts.append(
                                f"[Tool Use: {block.get('name', '')}({str(block.get('input', ''))[:100]})]"
                            )
                    elif isinstance(block, ToolUseBlock):
                        text_parts.append(f"[Tool Use: {block.name}({str(block.input)[:100]})]")
                    elif isinstance(block, TextBlock):
                        text_parts.append(block.text)
                content = "".join(text_parts)
            elif not isinstance(content, str):
                content = str(content)

            parts.append(f"{role}: {content[:500]}")
        return "\n".join(parts)
