from __future__ import annotations

import time
import traceback as tb
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from flowlens.recorder.context import SpanContext
from flowlens.schema import (
    Session,
    SessionMetadata,
    SessionStatus,
    Span,
    SpanStatus,
    TraceTree,
)
from flowlens.schema.events import (
    AgentOutputEvent,
    CheckpointEvent,
    DecisionEvent,
    ErrorEvent,
    EventType,
    HandoffEvent,
    LLMCallEvent,
    LLMResultEvent,
    MemoryReadEvent,
    MemoryWriteEvent,
    ReasoningEvent,
    SessionEndEvent,
    SessionStartEvent,
    SpanEndEvent,
    SpanEvent,
    SpanStartEvent,
    ToolCallEvent,
    ToolResultEvent,
    UserInputEvent,
    _now,
    _uuid,
)
from flowlens.storage.base import StorageBackend


class SessionRecorder:
    def __init__(
        self,
        agent_id: str = "default_agent",
        agent_type: str = "custom",
        storage: Optional[StorageBackend] = None,
        metadata: Optional[dict[str, Any]] = None,
        config: Optional[dict[str, Any]] = None,
        auto_checkpoint_interval: int = 5,
    ) -> None:
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.storage = storage
        self.config = config or {}
        self.auto_checkpoint_interval = auto_checkpoint_interval

        self.session: Optional[Session] = None
        self.span_ctx = SpanContext()
        self.trace_tree = TraceTree()
        self._checkpoint_counter = 0
        self._start_time: Optional[datetime] = None
        self._is_recording = False
        self.emitted_events: list[SpanEvent] = []

    # -- Session lifecycle --

    def start(self) -> str:
        now = _now()
        self._start_time = now

        self.session = Session(
            metadata=SessionMetadata(
                agent_id=self.agent_id,
                agent_type=self.agent_type,
                user_metadata=self.config.get("metadata", {}),
            ),
            start_time=now,
        )

        self._emit_event(SessionStartEvent(
            span_id="session",
            session_id=self.session.session_id,
            agent_id=self.agent_id,
            agent_type=self.agent_type,
            config=self.config,
            metadata={},
        ))

        self._start_root_span()
        self._is_recording = True
        self.session.span_count = 1
        return self.session.session_id

    def stop(self, status: SessionStatus = SessionStatus.COMPLETED) -> str:
        if not self._is_recording or not self.session:
            return ""

        current_span = self.span_ctx.current_span_id
        if current_span:
            self._end_span_internal(current_span)

        now = _now()
        duration_ms = (now - self._start_time).total_seconds() * 1000 if self._start_time else 0.0

        self._emit_event(SessionEndEvent(
            span_id="session",
            session_id=self.session.session_id,
            agent_id=self.agent_id,
            status=status.value,
            duration_ms=duration_ms,
        ))

        self.session.close(status)
        self.session.duration_ms = duration_ms

        if self.storage:
            import asyncio
            try:
                asyncio.get_event_loop().run_until_complete(self._save_session())
            except RuntimeError:
                pass

        self._is_recording = False
        return self.session.session_id

    def __enter__(self) -> SessionRecorder:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            if exc_val:
                self.record_error(
                    error_type=exc_type.__name__,
                    message=str(exc_val),
                    traceback_str="".join(tb.format_exception(exc_type, exc_val, exc_tb)),
                    severity="critical",
                )
            self.stop(SessionStatus.FAILED)
        else:
            self.stop(SessionStatus.COMPLETED)

    # -- Span management --

    def _start_root_span(self) -> str:
        assert self.session
        span_id = _uuid()
        span = Span(
            span_id=span_id,
            trace_id=self.session.session_id,
            session_id=self.session.session_id,
            agent_id=self.agent_id,
            name=f"session_{self.agent_id}",
            span_type="root",
            status=SpanStatus.RUNNING,
            start_time=_now(),
        )
        self.trace_tree.add_span(span)
        self.span_ctx.push(span_id, "root")

        self._emit_event(SpanStartEvent(
            span_id=span_id,
            session_id=self.session.session_id,
            agent_id=self.agent_id,
            span_name=span.name,
            span_type="root",
            trace_id=self.session.session_id,
        ))
        return span_id

    def start_span(
        self,
        name: str,
        span_type: str = "action",
        input_value: Any = None,
        parent_span_id: Optional[str] = None,
    ) -> str:
        assert self.session
        span_id = _uuid()
        parent = parent_span_id or self.span_ctx.current_span_id

        span = Span(
            span_id=span_id,
            parent_span_id=parent,
            trace_id=self.session.session_id,
            session_id=self.session.session_id,
            agent_id=self.agent_id,
            name=name,
            span_type=span_type,
            status=SpanStatus.RUNNING,
            start_time=_now(),
            input=input_value,
        )
        self.trace_tree.add_span(span)
        self.span_ctx.push(span_id, name)

        self._emit_event(SpanStartEvent(
            span_id=span_id,
            session_id=self.session.session_id,
            agent_id=self.agent_id,
            span_name=name,
            span_type=span_type,
            parent_span_id=parent,
            trace_id=self.session.session_id,
            input=input_value,
        ))

        if self.session:
            self.session.span_count += 1
        return span_id

    def end_span(
        self,
        span_id: str,
        status: SpanStatus = SpanStatus.COMPLETED,
        output: Any = None,
        error: Optional[dict[str, Any]] = None,
    ) -> None:
        self._end_span_internal(span_id, status, output, error)

    def _end_span_internal(
        self,
        span_id: str,
        status: SpanStatus = SpanStatus.COMPLETED,
        output: Any = None,
        error: Optional[dict[str, Any]] = None,
    ) -> None:
        span = self.trace_tree.get_span(span_id)
        if not span:
            return

        span.close(status)
        if output is not None:
            span.output = output
        if error:
            span.error = error

        self._emit_event(SpanEndEvent(
            span_id=span_id,
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            status=status.value,
            output=output,
            duration_ms=span.duration_ms,
            error=error,
        ))

        self.span_ctx.pop()

    # -- Event recording --

    def record_event(self, event: SpanEvent) -> None:
        self._emit_event(event)

    def record_reasoning(self, content: str, phase: Optional[str] = None) -> str:
        event = ReasoningEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            content=content,
            phase=phase,
        )
        return self._emit_event(event)

    def record_tool_call(self, tool_name: str, arguments: dict, tool_call_id: Optional[str] = None) -> str:
        tool_call_id = tool_call_id or _uuid()
        event = ToolCallEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            tool_name=tool_name,
            arguments=arguments,
            tool_call_id=tool_call_id,
        )
        self._emit_event(event)
        if self.session:
            self.session.tool_call_count += 1
        return tool_call_id

    def record_tool_result(
        self,
        tool_call_id: str,
        result: Any,
        success: bool = True,
        duration_ms: Optional[float] = None,
    ) -> str:
        event = ToolResultEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            tool_call_id=tool_call_id,
            result=result,
            success=success,
            duration_ms=duration_ms,
        )
        return self._emit_event(event)

    def record_decision(
        self,
        options: list[dict[str, Any]],
        selected: Optional[str] = None,
        confidence: Optional[float] = None,
        reasoning: Optional[str] = None,
    ) -> str:
        event = DecisionEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            options=options,
            selected=selected,
            confidence=confidence,
            reasoning=reasoning,
        )
        eid = self._emit_event(event)
        self._auto_checkpoint()
        return eid

    def record_memory_read(
        self,
        key: Optional[str] = None,
        query: Optional[str] = None,
        results: Any = None,
    ) -> str:
        event = MemoryReadEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            memory_key=key,
            query=query,
            results=results,
        )
        return self._emit_event(event)

    def record_memory_write(
        self,
        key: Optional[str] = None,
        content: Any = None,
        tier: Optional[str] = None,
        importance: Optional[float] = None,
    ) -> str:
        event = MemoryWriteEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            memory_key=key,
            content=content,
            memory_tier=tier,
            importance=importance,
        )
        return self._emit_event(event)

    def record_error(
        self,
        error_type: str,
        message: str,
        severity: str = "error",
        traceback_str: Optional[str] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        event = ErrorEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            error_type=error_type,
            message=message,
            severity=severity,
            traceback=traceback_str,
            context=context or {},
        )
        eid = self._emit_event(event)
        if self.session:
            self.session.error_count += 1
        return eid

    def record_llm_call(
        self,
        model: str,
        provider: str,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        event = LLMCallEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            model=model,
            provider=provider,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
        )
        return self._emit_event(event)

    def record_llm_result(
        self,
        model: str,
        provider: str,
        response: str,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        duration_ms: Optional[float] = None,
    ) -> str:
        event = LLMResultEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            model=model,
            provider=provider,
            response=response,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            duration_ms=duration_ms,
        )
        return self._emit_event(event)

    def record_user_input(self, content: str, source: str = "user") -> str:
        event = UserInputEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            content=content,
            source=source,
        )
        return self._emit_event(event)

    def record_agent_output(self, content: str, output_type: str = "text") -> str:
        event = AgentOutputEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            content=content,
            output_type=output_type,
        )
        return self._emit_event(event)

    def record_handoff(
        self,
        from_agent: str,
        to_agent: str,
        context: Optional[dict[str, Any]] = None,
        reason: Optional[str] = None,
    ) -> str:
        event = HandoffEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            from_agent=from_agent,
            to_agent=to_agent,
            context=context or {},
            reason=reason,
        )
        eid = self._emit_event(event)
        if self.session:
            self.session.handoff_count += 1
        return eid

    def create_checkpoint(self) -> str:
        event = CheckpointEvent(
            span_id=self.span_ctx.current_span_id or "",
            session_id=self.session.session_id if self.session else "",
            agent_id=self.agent_id,
            state=self._capture_state(),
            step_index=self._checkpoint_counter,
            span_stack=self.span_ctx.get_span_stack(),
        )
        self._checkpoint_counter += 1
        return self._emit_event(event)

    # -- Context managers for spans --

    @contextmanager
    def span(self, name: str, span_type: str = "action", input_value: Any = None):
        span_id = self.start_span(name, span_type, input_value)
        try:
            yield span_id
        except Exception as e:
            self._end_span_internal(
                span_id,
                SpanStatus.FAILED,
                error={"type": type(e).__name__, "message": str(e)},
            )
            raise
        else:
            self._end_span_internal(span_id, SpanStatus.COMPLETED)

    @contextmanager
    def tool_span(self, tool_name: str, arguments: dict):
        span_id = self.start_span(tool_name, "tool", arguments)
        tool_call_id = self.record_tool_call(tool_name, arguments)
        start = time.monotonic()
        try:
            yield tool_call_id
        except Exception as e:
            duration = (time.monotonic() - start) * 1000
            self.record_tool_result(tool_call_id, str(e), success=False, duration_ms=duration)
            self._end_span_internal(
                span_id, SpanStatus.FAILED,
                error={"type": type(e).__name__, "message": str(e)},
            )
            raise
        else:
            self._end_span_internal(span_id, SpanStatus.COMPLETED)

    def complete_tool(self, tool_call_id: str, result: Any, success: bool = True) -> None:
        span_id = self.span_ctx.current_span_id
        if success:
            self.record_tool_result(tool_call_id, result, success=True)
        else:
            self.record_tool_result(tool_call_id, str(result), success=False)
        if span_id and span_id in self.trace_tree.all_spans:
            span = self.trace_tree.all_spans[span_id]
            if span.end_time is None:
                if success:
                    self._end_span_internal(span_id, SpanStatus.COMPLETED, output=result)
                else:
                    self._end_span_internal(
                        span_id, SpanStatus.FAILED,
                        output=str(result),
                        error={"message": str(result)},
                    )

    @contextmanager
    def llm_span(self, model: str, provider: str, prompt: str, **kwargs):
        span_id = self.start_span(f"llm_{model}", "llm", {"prompt": prompt[:200]})
        self.record_llm_call(model, provider, prompt, **kwargs)
        start = time.monotonic()
        try:
            yield None
        except Exception as e:
            duration = (time.monotonic() - start) * 1000
            self.record_llm_result(model, provider, str(e), duration_ms=duration)
            self._end_span_internal(
                span_id, SpanStatus.FAILED,
                error={"type": type(e).__name__, "message": str(e)},
            )
            raise

    def complete_llm(self, response: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        span = None
        for s in self.trace_tree.all_spans.values():
            if s.span_type == "llm" and s.status == SpanStatus.RUNNING:
                span = s
                break
        if span:
            duration = 0.0
            if span.start_time:
                duration = (_now() - span.start_time).total_seconds() * 1000
            if span.session_id:
                self.record_llm_result(span.name.replace("llm_", ""), "", response,
                                       prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                                       duration_ms=duration)
            self._end_span_internal(span.span_id, SpanStatus.COMPLETED, output=response)

    # -- Internal helpers --

    def _emit_event(self, event: SpanEvent) -> str:
        self.emitted_events.append(event)
        if self.session:
            self.session.event_count += 1
        if self.storage:
            import asyncio
            try:
                asyncio.get_event_loop().run_until_complete(
                    self.storage.save_event(event)
                )
            except (RuntimeError, Exception):
                pass
        return event.event_id

    def _auto_checkpoint(self) -> None:
        if self._checkpoint_counter % self.auto_checkpoint_interval == 0:
            self.create_checkpoint()

    def _capture_state(self) -> dict[str, Any]:
        return {
            "current_span_id": self.span_ctx.current_span_id,
            "span_stack": self.span_ctx.get_span_stack(),
            "event_count": self.session.event_count if self.session else 0,
            "timestamp": _now().isoformat(),
        }

    async def _save_session(self) -> None:
        if self.storage and self.session:
            await self.storage.save_session(self.session)
            for span in self.trace_tree.all_spans.values():
                await self.storage.save_span(span)
