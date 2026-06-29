from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class EventType(str, Enum):
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    SPAN_START = "span_start"
    SPAN_END = "span_end"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    DECISION = "decision"
    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"
    ERROR = "error"
    LLM_CALL = "llm_call"
    LLM_RESULT = "llm_result"
    STATE_SNAPSHOT = "state_snapshot"
    USER_INPUT = "user_input"
    AGENT_OUTPUT = "agent_output"
    HANDOFF = "handoff"
    CHECKPOINT = "checkpoint"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid4())


class SpanEvent(BaseModel):
    event_id: str = Field(default_factory=_uuid)
    event_type: EventType
    timestamp: datetime = Field(default_factory=_now)
    span_id: str
    session_id: str
    agent_id: Optional[str] = None
    data: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True, "extra": "ignore"}


class SessionStartEvent(SpanEvent):
    event_type: EventType = EventType.SESSION_START
    agent_type: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionEndEvent(SpanEvent):
    event_type: EventType = EventType.SESSION_END
    status: str = "completed"
    summary: Optional[str] = None
    duration_ms: Optional[float] = None


class SpanStartEvent(SpanEvent):
    event_type: EventType = EventType.SPAN_START
    span_name: str = ""
    span_type: str = ""
    parent_span_id: Optional[str] = None
    trace_id: str = ""
    input: Optional[Any] = None


class SpanEndEvent(SpanEvent):
    event_type: EventType = EventType.SPAN_END
    status: str = "completed"
    output: Optional[Any] = None
    duration_ms: Optional[float] = None
    error: Optional[dict[str, Any]] = None


class ReasoningEvent(SpanEvent):
    event_type: EventType = EventType.REASONING
    content: str = ""
    phase: Optional[str] = None


class ToolCallEvent(SpanEvent):
    event_type: EventType = EventType.TOOL_CALL
    tool_name: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    tool_call_id: Optional[str] = None


class ToolResultEvent(SpanEvent):
    event_type: EventType = EventType.TOOL_RESULT
    tool_call_id: str = ""
    result: Any = None
    success: bool = True
    duration_ms: Optional[float] = None


class DecisionEvent(SpanEvent):
    event_type: EventType = EventType.DECISION
    options: list[dict[str, Any]] = Field(default_factory=list)
    selected: Optional[str] = None
    confidence: Optional[float] = None
    reasoning: Optional[str] = None


class MemoryReadEvent(SpanEvent):
    event_type: EventType = EventType.MEMORY_READ
    memory_key: Optional[str] = None
    query: Optional[str] = None
    results: Optional[Any] = None


class MemoryWriteEvent(SpanEvent):
    event_type: EventType = EventType.MEMORY_WRITE
    memory_key: Optional[str] = None
    content: Any = None
    memory_tier: Optional[str] = None
    importance: Optional[float] = None


class ErrorEvent(SpanEvent):
    event_type: EventType = EventType.ERROR
    error_type: str = ""
    message: str = ""
    traceback: Optional[str] = None
    severity: str = "error"
    context: dict[str, Any] = Field(default_factory=dict)


class LLMCallEvent(SpanEvent):
    event_type: EventType = EventType.LLM_CALL
    model: str = ""
    provider: str = ""
    prompt: str = ""
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    system_prompt: Optional[str] = None


class LLMResultEvent(SpanEvent):
    event_type: EventType = EventType.LLM_RESULT
    model: str = ""
    provider: str = ""
    response: str = ""
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    duration_ms: Optional[float] = None


class UserInputEvent(SpanEvent):
    event_type: EventType = EventType.USER_INPUT
    content: str = ""
    source: str = "user"


class AgentOutputEvent(SpanEvent):
    event_type: EventType = EventType.AGENT_OUTPUT
    content: str = ""
    output_type: str = "text"


class HandoffEvent(SpanEvent):
    event_type: EventType = EventType.HANDOFF
    from_agent: str = ""
    to_agent: str = ""
    context: dict[str, Any] = Field(default_factory=dict)
    reason: Optional[str] = None


class CheckpointEvent(SpanEvent):
    event_type: EventType = EventType.CHECKPOINT
    state: dict[str, Any] = Field(default_factory=dict)
    step_index: int = 0
    span_stack: list[str] = Field(default_factory=list)


EVENT_TYPE_MAP: dict[EventType, type[SpanEvent]] = {
    EventType.SESSION_START: SessionStartEvent,
    EventType.SESSION_END: SessionEndEvent,
    EventType.SPAN_START: SpanStartEvent,
    EventType.SPAN_END: SpanEndEvent,
    EventType.REASONING: ReasoningEvent,
    EventType.TOOL_CALL: ToolCallEvent,
    EventType.TOOL_RESULT: ToolResultEvent,
    EventType.DECISION: DecisionEvent,
    EventType.MEMORY_READ: MemoryReadEvent,
    EventType.MEMORY_WRITE: MemoryWriteEvent,
    EventType.ERROR: ErrorEvent,
    EventType.LLM_CALL: LLMCallEvent,
    EventType.LLM_RESULT: LLMResultEvent,
    EventType.USER_INPUT: UserInputEvent,
    EventType.AGENT_OUTPUT: AgentOutputEvent,
    EventType.HANDOFF: HandoffEvent,
    EventType.CHECKPOINT: CheckpointEvent,
    EventType.STATE_SNAPSHOT: SpanEvent,
}


def deserialize_event(data: dict[str, Any]) -> SpanEvent:
    event_type = EventType(data.get("event_type", ""))
    cls = EVENT_TYPE_MAP.get(event_type, SpanEvent)
    return cls(**data)


def get_event_field(event: SpanEvent, field: str, default: Any = None) -> Any:
    val = getattr(event, field, None)
    if val is not None:
        return val
    return event.data.get(field, default)
