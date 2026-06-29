from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from flowlens.schema import Session, SessionSummary, Span, SpanEvent


class StorageBackend(ABC):
    @abstractmethod
    async def initialize(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def save_session(self, session: Session) -> None: ...

    @abstractmethod
    async def update_session(self, session: Session) -> None: ...

    @abstractmethod
    async def get_session(self, session_id: str) -> Optional[Session]: ...

    @abstractmethod
    async def list_sessions(
        self,
        limit: int = 50,
        offset: int = 0,
        status: Optional[str] = None,
        agent_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        search: Optional[str] = None,
        sort_by: str = "start_time",
        sort_desc: bool = True,
    ) -> list[SessionSummary]: ...

    @abstractmethod
    async def count_sessions(
        self,
        status: Optional[str] = None,
        agent_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        search: Optional[str] = None,
    ) -> int: ...

    @abstractmethod
    async def search_events(
        self,
        query: str,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[SpanEvent]: ...

    @abstractmethod
    async def save_span(self, span: Span) -> None: ...

    @abstractmethod
    async def update_span(self, span: Span) -> None: ...

    @abstractmethod
    async def get_span(self, span_id: str) -> Optional[Span]: ...

    @abstractmethod
    async def get_session_spans(self, session_id: str) -> list[Span]: ...

    @abstractmethod
    async def save_event(self, event: SpanEvent) -> None: ...

    @abstractmethod
    async def get_session_events(self, session_id: str) -> list[SpanEvent]: ...

    @abstractmethod
    async def get_span_events(self, span_id: str) -> list[SpanEvent]: ...

    @abstractmethod
    async def delete_session(self, session_id: str) -> bool: ...

    @abstractmethod
    async def get_stats(self) -> dict[str, Any]: ...
