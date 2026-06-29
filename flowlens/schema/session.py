from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class SessionStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CRASHED = "crashed"
    CANCELLED = "cancelled"


class SessionMetadata(BaseModel):
    agent_id: str
    agent_type: str
    tags: list[str] = Field(default_factory=list)
    user_metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"frozen": True}


class Session(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    metadata: SessionMetadata
    status: SessionStatus = SessionStatus.RUNNING
    start_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = None
    event_count: int = 0
    span_count: int = 0
    error_count: int = 0
    tool_call_count: int = 0
    handoff_count: int = 0
    reliability_score: Optional[float] = None
    summary: Optional[str] = None
    tags: list[str] = Field(default_factory=list)

    model_config = {"frozen": False, "validate_assignment": True}

    @field_validator("reliability_score")
    @classmethod
    def validate_score(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 100.0):
            raise ValueError("reliability_score must be between 0 and 100")
        return v

    def close(self, status: SessionStatus = SessionStatus.COMPLETED) -> None:
        self.status = status
        self.end_time = datetime.now(timezone.utc)
        if self.start_time and self.end_time:
            self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000


class SessionSummary(BaseModel):
    session_id: str
    agent_id: str
    agent_type: str
    status: SessionStatus
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: Optional[float] = None
    event_count: int
    span_count: int
    error_count: int
    tool_call_count: int
    reliability_score: Optional[float] = None
    tags: list[str] = Field(default_factory=list)
    summary: Optional[str] = None
