from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from flowlens.schema import Session, SessionSummary, Span, SpanEvent, deserialize_event
from flowlens.storage.base import StorageBackend


class FileSystemStorage(StorageBackend):
    def __init__(self, base_path: str = "~/.flowlens/exports"):
        self._base = Path(base_path).expanduser()

    async def initialize(self) -> None:
        self._base.mkdir(parents=True, exist_ok=True)

    async def close(self) -> None:
        pass

    def _session_dir(self, session_id: str) -> Path:
        return self._base / session_id

    def _session_file(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "session.json"

    def _spans_file(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "spans.jsonl"

    def _events_file(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "events.jsonl"

    async def save_session(self, session: Session) -> None:
        sdir = self._session_dir(session.session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        data = session.model_dump(mode="json")
        with open(self._session_file(session.session_id), "w") as f:
            json.dump(data, f, indent=2)

    async def update_session(self, session: Session) -> None:
        await self.save_session(session)

    async def get_session(self, session_id: str) -> Optional[Session]:
        path = self._session_file(session_id)
        if not path.exists():
            return None
        with open(path) as f:
            data = json.load(f)
        return Session(**data)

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
    ) -> list[SessionSummary]:
        sessions = []
        for d in sorted(self._base.iterdir(), reverse=sort_desc):
            if not d.is_dir():
                continue
            sfile = d / "session.json"
            if not sfile.exists():
                continue
            with open(sfile) as f:
                data = json.load(f)
            if status and data.get("status") != status:
                continue
            if agent_id and data.get("metadata", {}).get("agent_id") != agent_id:
                continue
            if tags:
                session_tags = data.get("tags", [])
                if not any(t in session_tags for t in tags):
                    continue
            if search:
                sl = search.lower()
                sid = data.get("session_id", "").lower()
                aid = data.get("metadata", {}).get("agent_id", "").lower()
                summ = data.get("summary", "").lower() if data.get("summary") else ""
                if sl not in sid and sl not in aid and sl not in summ:
                    continue
            sessions.append(SessionSummary(
                session_id=data["session_id"],
                agent_id=data.get("metadata", {}).get("agent_id", ""),
                agent_type=data.get("metadata", {}).get("agent_type", ""),
                status=data["status"],
                start_time=datetime.fromisoformat(data["start_time"]),
                end_time=datetime.fromisoformat(data["end_time"]) if data.get("end_time") else None,
                duration_ms=data.get("duration_ms"),
                event_count=data.get("event_count", 0),
                span_count=data.get("span_count", 0),
                error_count=data.get("error_count", 0),
                tool_call_count=data.get("tool_call_count", 0),
                reliability_score=data.get("reliability_score"),
                tags=data.get("tags", []),
                summary=data.get("summary"),
            ))
        return sessions[offset:offset + limit]

    async def count_sessions(
        self, status: Optional[str] = None, agent_id: Optional[str] = None,
        tags: Optional[list[str]] = None, search: Optional[str] = None,
    ) -> int:
        sessions = await self.list_sessions(
            status=status, agent_id=agent_id, tags=tags, search=search, limit=10000,
        )
        return len(sessions)

    async def search_events(
        self, query: str, session_id: Optional[str] = None, limit: int = 50,
    ) -> list[SpanEvent]:
        results = []
        for d in self._base.iterdir():
            if not d.is_dir():
                continue
            if session_id and d.name != session_id:
                continue
            efile = d / "events.jsonl"
            if not efile.exists():
                continue
            with open(efile) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if query.lower() in line.lower():
                        evt = deserialize_event(json.loads(line))
                        results.append(evt)
                        if len(results) >= limit:
                            return results
        return results[:limit]

    async def save_span(self, span: Span) -> None:
        sdir = self._session_dir(span.session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        with open(self._spans_file(span.session_id), "a") as f:
            f.write(json.dumps(span.model_dump(mode="json")) + "\n")

    async def update_span(self, span: Span) -> None:
        spans = await self.get_session_spans(span.session_id)
        found = False
        for i, s in enumerate(spans):
            if s.span_id == span.span_id:
                spans[i] = span
                found = True
                break
        if not found:
            spans.append(span)
        sdir = self._session_dir(span.session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        with open(self._spans_file(span.session_id), "w") as f:
            for s in spans:
                f.write(json.dumps(s.model_dump(mode="json")) + "\n")

    async def get_span(self, span_id: str) -> Optional[Span]:
        for d in self._base.iterdir():
            if not d.is_dir():
                continue
            sfile = d / "spans.jsonl"
            if not sfile.exists():
                continue
            with open(sfile) as f:
                for line in f:
                    data = json.loads(line.strip())
                    if data["span_id"] == span_id:
                        return Span(**data)
        return None

    async def get_session_spans(self, session_id: str) -> list[Span]:
        sfile = self._spans_file(session_id)
        if not sfile.exists():
            return []
        spans = []
        with open(sfile) as f:
            for line in f:
                line = line.strip()
                if line:
                    spans.append(Span(**json.loads(line)))
        return spans

    async def save_event(self, event: SpanEvent) -> None:
        sdir = self._session_dir(event.session_id)
        sdir.mkdir(parents=True, exist_ok=True)
        data = event.model_dump(mode="json")
        data["event_type"] = event.event_type.value
        with open(self._events_file(event.session_id), "a") as f:
            f.write(json.dumps(data) + "\n")

    async def get_session_events(self, session_id: str) -> list[SpanEvent]:
        efile = self._events_file(session_id)
        if not efile.exists():
            return []
        events = []
        with open(efile) as f:
            for line in f:
                line = line.strip()
                if line:
                    events.append(deserialize_event(json.loads(line)))
        return events

    async def get_span_events(self, span_id: str) -> list[SpanEvent]:
        all_events = []
        for d in self._base.iterdir():
            if not d.is_dir():
                continue
            efile = d / "events.jsonl"
            if not efile.exists():
                continue
            with open(efile) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        evt = deserialize_event(json.loads(line))
                        if evt.span_id == span_id:
                            all_events.append(evt)
        return all_events

    async def delete_session(self, session_id: str) -> bool:
        sdir = self._session_dir(session_id)
        if sdir.exists():
            import shutil
            shutil.rmtree(sdir)
            return True
        return False

    async def get_stats(self) -> dict[str, Any]:
        sessions = 0
        for d in self._base.iterdir():
            if d.is_dir() and (d / "session.json").exists():
                sessions += 1
        return {"total_sessions": sessions}
