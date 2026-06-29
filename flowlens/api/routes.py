from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

from flowlens.analysis.diagnostics import DiagnosticsEngine
from flowlens.analysis.reliability import ReliabilityScorer
from flowlens.storage.base import StorageBackend
from flowlens.storage.sqlite import SQLiteStorage


def create_router(storage: Optional[StorageBackend] = None) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["flowlens"])

    st = storage or SQLiteStorage()

    @router.on_event("startup")
    async def startup():
        if hasattr(st, "initialize"):
            import asyncio
            await st.initialize()

    @router.get("/sessions")
    async def list_sessions(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        status: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> dict:
        sessions = await st.list_sessions(
            limit=limit, offset=offset, status=status, agent_id=agent_id,
        )
        total = await st.count_sessions(status=status, agent_id=agent_id)
        return {
            "sessions": [s.model_dump(mode="json") for s in sessions],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @router.get("/sessions/{session_id}")
    async def get_session(session_id: str) -> dict:
        session = await st.get_session(session_id)
        if not session:
            raise HTTPException(404, "Session not found")
        return session.model_dump(mode="json")

    @router.get("/sessions/{session_id}/events")
    async def get_session_events(
        session_id: str,
        limit: int = Query(500, ge=1, le=5000),
    ) -> list[dict]:
        events = await st.get_session_events(session_id)
        return [e.model_dump(mode="json") for e in events[:limit]]

    @router.get("/sessions/{session_id}/spans")
    async def get_session_spans(session_id: str) -> list[dict]:
        spans = await st.get_session_spans(session_id)
        return [s.model_dump(mode="json") for s in spans]

    @router.get("/sessions/{session_id}/analysis")
    async def analyze_session(
        session_id: str,
        provider: Optional[str] = Query(None),
    ) -> dict:
        session = await st.get_session(session_id)
        if not session:
            raise HTTPException(404, "Session not found")

        events = await st.get_session_events(session_id)
        spans = await st.get_session_spans(session_id)

        scorer = ReliabilityScorer()
        score = scorer.compute(session, events, spans)

        diagnostics = DiagnosticsEngine()
        diagnoses = await diagnostics.analyze(session, events, spans)

        return {
            "session_id": session_id,
            "reliability_score": score,
            "score_label": ReliabilityScorer.get_score_label(score),
            "diagnoses": diagnoses,
        }

    @router.delete("/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict:
        deleted = await st.delete_session(session_id)
        if not deleted:
            raise HTTPException(404, "Session not found")
        return {"deleted": True, "session_id": session_id}

    @router.get("/stats")
    async def get_stats() -> dict:
        return await st.get_stats()

    return router
