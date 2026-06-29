from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class SpanStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Span(BaseModel):
    span_id: str = Field(default_factory=lambda: str(uuid4()))
    parent_span_id: Optional[str] = None
    trace_id: str = ""
    session_id: str = ""
    agent_id: str = ""
    name: str = ""
    span_type: str = ""
    start_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = None
    status: SpanStatus = SpanStatus.CREATED
    input: Optional[Any] = None
    output: Optional[Any] = None
    error: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    child_count: int = 0
    event_count: int = 0

    model_config = {"frozen": False}

    def close(self, status: SpanStatus = SpanStatus.COMPLETED) -> None:
        self.status = status
        self.end_time = datetime.now(timezone.utc)
        if self.start_time and self.end_time:
            self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000


class TraceTree(BaseModel):
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    session_id: str = ""
    root_spans: list[Span] = Field(default_factory=list)
    all_spans: dict[str, Span] = Field(default_factory=dict)

    def add_span(self, span: Span) -> None:
        self.all_spans[span.span_id] = span
        if span.parent_span_id is None:
            self.root_spans.append(span)
        else:
            parent = self.all_spans.get(span.parent_span_id)
            if parent:
                parent.child_count += 1

    def get_span(self, span_id: str) -> Optional[Span]:
        return self.all_spans.get(span_id)

    def get_children(self, span_id: str) -> list[Span]:
        return [s for s in self.all_spans.values() if s.parent_span_id == span_id]

    def get_path_to_root(self, span_id: str) -> list[Span]:
        path: list[Span] = []
        current = self.all_spans.get(span_id)
        while current is not None:
            path.append(current)
            current = self.all_spans.get(current.parent_span_id) if current.parent_span_id else None
        return path

    def get_depth(self, span_id: str) -> int:
        return len(self.get_path_to_root(span_id))

    def total_duration_ms(self) -> Optional[float]:
        if not self.root_spans:
            return None
        start = min(s.start_time for s in self.root_spans if s.start_time)
        ends = [s.end_time for s in self.root_spans if s.end_time]
        if not ends:
            return None
        end = max(ends)
        return (end - start).total_seconds() * 1000
