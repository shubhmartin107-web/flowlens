from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from flowlens.schema import (
    Session,
    SessionMetadata,
    SessionStatus,
    SessionSummary,
    Span,
    SpanEvent,
    SpanStatus,
    deserialize_event,
)
from flowlens.storage.base import StorageBackend


class SQLiteStorage(StorageBackend):
    def __init__(self, db_path: str = "~/.flowlens/sessions.db"):
        self._db_path = str(Path(db_path).expanduser())
        self._conn: Optional[sqlite3.Connection] = None

    async def initialize(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _create_tables(self) -> None:
        assert self._conn
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                agent_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'running',
                start_time TEXT NOT NULL,
                end_time TEXT,
                duration_ms REAL,
                event_count INTEGER DEFAULT 0,
                span_count INTEGER DEFAULT 0,
                error_count INTEGER DEFAULT 0,
                tool_call_count INTEGER DEFAULT 0,
                handoff_count INTEGER DEFAULT 0,
                reliability_score REAL,
                summary TEXT,
                tags TEXT DEFAULT '[]',
                metadata_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS spans (
                span_id TEXT PRIMARY KEY,
                parent_span_id TEXT,
                trace_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                name TEXT NOT NULL,
                span_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'created',
                start_time TEXT NOT NULL,
                end_time TEXT,
                duration_ms REAL,
                input_json TEXT,
                output_json TEXT,
                error_json TEXT,
                metadata_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                span_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                agent_id TEXT,
                data_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
            CREATE INDEX IF NOT EXISTS idx_events_span ON events(span_id);
            CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
            CREATE INDEX IF NOT EXISTS idx_spans_session ON spans(session_id);
            CREATE INDEX IF NOT EXISTS idx_spans_parent ON spans(parent_span_id);
        """)
        self._conn.commit()

    async def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def _conn_checked(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteStorage not initialized")
        return self._conn

    # -- Session operations --

    async def save_session(self, session: Session) -> None:
        conn = self._conn_checked()
        conn.execute(
            """INSERT OR REPLACE INTO sessions
               (id, agent_id, agent_type, status, start_time, end_time,
                duration_ms, event_count, span_count, error_count,
                tool_call_count, handoff_count, reliability_score,
                summary, tags, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session.session_id,
                session.metadata.agent_id,
                session.metadata.agent_type,
                session.status.value,
                session.start_time.isoformat(),
                session.end_time.isoformat() if session.end_time else None,
                session.duration_ms,
                session.event_count,
                session.span_count,
                session.error_count,
                session.tool_call_count,
                session.handoff_count,
                session.reliability_score,
                session.summary,
                json.dumps(session.tags),
                json.dumps(session.metadata.user_metadata),
            ),
        )
        conn.commit()

    async def update_session(self, session: Session) -> None:
        await self.save_session(session)

    async def get_session(self, session_id: str) -> Optional[Session]:
        conn = self._conn_checked()
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return self._row_to_session(row) if row else None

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
        conn = self._conn_checked()
        order = "DESC" if sort_desc else "ASC"
        valid_sort = {"start_time", "end_time", "duration_ms", "event_count",
                       "error_count", "reliability_score"}
        sort_col = sort_by if sort_by in valid_sort else "start_time"

        conditions = []
        params: list[Any] = []
        if status:
            conditions.append("status = ?")
            params.append(status)
        if agent_id:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if tags:
            tag_conditions = " OR ".join(["tags LIKE ?" for _ in tags])
            conditions.append(f"({tag_conditions})")
            params.extend([f"%{t}%" for t in tags])
        if search:
            conditions.append("(agent_id LIKE ? OR id LIKE ? OR summary LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])

        where = "WHERE " + " AND ".join(conditions) if conditions else ""

        query = f"""SELECT id, agent_id, agent_type, status, start_time, end_time,
                           duration_ms, event_count, span_count, error_count,
                           tool_call_count, reliability_score, tags, summary
                    FROM sessions {where}
                    ORDER BY {sort_col} {order}
                    LIMIT ? OFFSET ?"""
        params.extend([limit, offset])

        rows = conn.execute(query, params).fetchall()
        return [self._row_to_summary(r) for r in rows]

    async def count_sessions(
        self,
        status: Optional[str] = None,
        agent_id: Optional[str] = None,
        tags: Optional[list[str]] = None,
        search: Optional[str] = None,
    ) -> int:
        conn = self._conn_checked()
        conditions = []
        params: list[Any] = []
        if status:
            conditions.append("status = ?")
            params.append(status)
        if agent_id:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if tags:
            tag_conditions = " OR ".join(["tags LIKE ?" for _ in tags])
            conditions.append(f"({tag_conditions})")
            params.extend([f"%{t}%" for t in tags])
        if search:
            conditions.append("(agent_id LIKE ? OR id LIKE ? OR summary LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        row = conn.execute(
            f"SELECT COUNT(*) as cnt FROM sessions {where}", params
        ).fetchone()
        return row["cnt"] if row else 0

    # -- Span operations --

    async def save_span(self, span: Span) -> None:
        conn = self._conn_checked()
        conn.execute(
            """INSERT OR REPLACE INTO spans
               (span_id, parent_span_id, trace_id, session_id, agent_id,
                name, span_type, status, start_time, end_time, duration_ms,
                input_json, output_json, error_json, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                span.span_id,
                span.parent_span_id,
                span.trace_id,
                span.session_id,
                span.agent_id,
                span.name,
                span.span_type,
                span.status.value,
                span.start_time.isoformat(),
                span.end_time.isoformat() if span.end_time else None,
                span.duration_ms,
                json.dumps(span.input) if span.input is not None else None,
                json.dumps(span.output) if span.output is not None else None,
                json.dumps(span.error) if span.error else None,
                json.dumps(span.metadata),
            ),
        )
        conn.commit()

    async def update_span(self, span: Span) -> None:
        await self.save_span(span)

    async def get_span(self, span_id: str) -> Optional[Span]:
        conn = self._conn_checked()
        row = conn.execute(
            "SELECT * FROM spans WHERE span_id = ?", (span_id,)
        ).fetchone()
        return self._row_to_span(row) if row else None

    async def get_session_spans(self, session_id: str) -> list[Span]:
        conn = self._conn_checked()
        rows = conn.execute(
            "SELECT * FROM spans WHERE session_id = ? ORDER BY start_time",
            (session_id,),
        ).fetchall()
        return [self._row_to_span(r) for r in rows]

    # -- Event operations --

    async def save_event(self, event: SpanEvent) -> None:
        conn = self._conn_checked()
        event_data = event.model_dump(mode="json")
        data = {k: v for k, v in event_data.items()
                if k not in {"event_id", "session_id", "span_id", "event_type", "timestamp", "agent_id"}}
        conn.execute(
            """INSERT OR REPLACE INTO events
               (event_id, session_id, span_id, event_type, timestamp, agent_id, data_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.session_id,
                event.span_id,
                event.event_type.value,
                event.timestamp.isoformat(),
                event.agent_id,
                json.dumps(data),
            ),
        )
        conn.commit()

    async def get_session_events(self, session_id: str) -> list[SpanEvent]:
        conn = self._conn_checked()
        rows = conn.execute(
            "SELECT * FROM events WHERE session_id = ? ORDER BY timestamp",
            (session_id,),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    async def search_events(
        self,
        query: str,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[SpanEvent]:
        conn = self._conn_checked()
        conditions = ["(data_json LIKE ? OR event_type LIKE ?)"]
        params: list[Any] = [f"%{query}%", f"%{query}%"]
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        where = "WHERE " + " AND ".join(conditions)
        rows = conn.execute(
            f"SELECT * FROM events {where} ORDER BY timestamp LIMIT ?",
            params + [limit],
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    async def get_span_events(self, span_id: str) -> list[SpanEvent]:
        conn = self._conn_checked()
        rows = conn.execute(
            "SELECT * FROM events WHERE span_id = ? ORDER BY timestamp",
            (span_id,),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    async def delete_session(self, session_id: str) -> bool:
        conn = self._conn_checked()
        conn.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM spans WHERE session_id = ?", (session_id,))
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        return cur.rowcount > 0

    async def get_stats(self) -> dict[str, Any]:
        conn = self._conn_checked()
        total = conn.execute("SELECT COUNT(*) as c FROM sessions").fetchone()
        by_status = conn.execute(
            "SELECT status, COUNT(*) as c FROM sessions GROUP BY status"
        ).fetchall()
        events = conn.execute("SELECT COUNT(*) as c FROM events").fetchone()
        return {
            "total_sessions": total["c"] if total else 0,
            "sessions_by_status": {
                r["status"]: r["c"] for r in by_status
            },
            "total_events": events["c"] if events else 0,
        }

    # -- Row conversion helpers --

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> Session:
        return Session(
            session_id=row["id"],
            metadata=SessionMetadata(
                agent_id=row["agent_id"],
                agent_type=row["agent_type"],
                user_metadata=json.loads(row["metadata_json"] or "{}"),
            ),
            status=SessionStatus(row["status"]),
            start_time=datetime.fromisoformat(row["start_time"]),
            end_time=datetime.fromisoformat(row["end_time"]) if row["end_time"] else None,
            duration_ms=row["duration_ms"],
            event_count=row["event_count"] or 0,
            span_count=row["span_count"] or 0,
            error_count=row["error_count"] or 0,
            tool_call_count=row["tool_call_count"] or 0,
            handoff_count=row["handoff_count"] or 0,
            reliability_score=row["reliability_score"],
            summary=row["summary"],
            tags=json.loads(row["tags"] or "[]"),
        )

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> SessionSummary:
        return SessionSummary(
            session_id=row["id"],
            agent_id=row["agent_id"],
            agent_type=row["agent_type"],
            status=SessionStatus(row["status"]),
            start_time=datetime.fromisoformat(row["start_time"]),
            end_time=datetime.fromisoformat(row["end_time"]) if row["end_time"] else None,
            duration_ms=row["duration_ms"],
            event_count=row["event_count"] or 0,
            span_count=row["span_count"] or 0,
            error_count=row["error_count"] or 0,
            tool_call_count=row["tool_call_count"] or 0,
            reliability_score=row["reliability_score"],
            tags=json.loads(row["tags"] or "[]"),
            summary=row["summary"],
        )

    @staticmethod
    def _row_to_span(row: sqlite3.Row) -> Span:
        return Span(
            span_id=row["span_id"],
            parent_span_id=row["parent_span_id"],
            trace_id=row["trace_id"],
            session_id=row["session_id"],
            agent_id=row["agent_id"],
            name=row["name"],
            span_type=row["span_type"],
            status=SpanStatus(row["status"]),
            start_time=datetime.fromisoformat(row["start_time"]),
            end_time=datetime.fromisoformat(row["end_time"]) if row["end_time"] else None,
            duration_ms=row["duration_ms"],
            input=json.loads(row["input_json"]) if row["input_json"] else None,
            output=json.loads(row["output_json"]) if row["output_json"] else None,
            error=json.loads(row["error_json"]) if row["error_json"] else None,
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> SpanEvent:
        data = json.loads(row["data_json"] or "{}")
        data["event_type"] = row["event_type"]
        data["event_id"] = row["event_id"]
        data["session_id"] = row["session_id"]
        data["span_id"] = row["span_id"]
        data["timestamp"] = row["timestamp"]
        data["agent_id"] = row["agent_id"]
        return deserialize_event(data)
