from __future__ import annotations

from typing import Any, Optional

from flowlens.integrations.base import FlowLensIntegration
from flowlens.recorder import SessionRecorder

try:
    from memora.core.memory import MemoryItem, MemoryTier
    from memora.storage.base import StorageQuery
    MEMORA_AVAILABLE = True
except ImportError:
    MEMORA_AVAILABLE = False
    MemoryItem = Any
    MemoryTier = Any
    StorageQuery = Any


class MemoraTracer(FlowLensIntegration):
    """Instruments a Memora agent to emit FlowLens trace events for memory operations."""

    def __init__(self) -> None:
        self._recorder: Optional[SessionRecorder] = None

    def get_name(self) -> str:
        return "memora"

    def instrument(self, recorder: SessionRecorder) -> Any:
        self._recorder = recorder

        if not MEMORA_AVAILABLE:
            return None

        from memora.agent.base import MemoraAgent

        original_observe = MemoraAgent.observe
        original_remember = MemoraAgent.remember
        original_store_fact = MemoraAgent.store_fact
        original_get_context = MemoraAgent.get_context

        tracer = self

        async def traced_observe(self_agent, content: str, source: str = "perception",
                                 importance: float = 0.5, tags: Optional[list[str]] = None) -> MemoryItem:
            item = await original_observe(self_agent, content, source, importance, tags)
            if tracer._recorder:
                tracer._recorder.record_memory_write(
                    key=item.id if hasattr(item, 'id') else None,
                    content=content[:200],
                    tier="working",
                    importance=importance,
                )
                tracer._recorder.record_reasoning(
                    content=f"Observed: {content[:200]}",
                    phase="memory_write",
                )
            return item

        async def traced_remember(self_agent, query: str, top_k: int = 10) -> list[MemoryItem]:
            results = await original_remember(self_agent, query, top_k)
            if tracer._recorder:
                tracer._recorder.record_memory_read(
                    query=query,
                    results=[str(r)[:200] for r in results[:3]],
                )
            return results

        async def traced_store_fact(self_agent, subject: str, predicate: str,
                                    object_val: str, importance: float = 0.5) -> None:
            if tracer._recorder:
                tracer._recorder.record_memory_write(
                    key=f"fact:{subject}:{predicate}",
                    content=f"{subject} {predicate} {object_val}",
                    tier="structured",
                    importance=importance,
                )
            return await original_store_fact(self_agent, subject, predicate, object_val, importance)

        async def traced_get_context(self_agent, query: str) -> str:
            if tracer._recorder:
                tracer._recorder.record_memory_read(query=query)
            return await original_get_context(self_agent, query)

        MemoraAgent.observe = traced_observe
        MemoraAgent.remember = traced_remember
        MemoraAgent.store_fact = traced_store_fact
        MemoraAgent.get_context = traced_get_context

        return self

    def uninstrument(self) -> None:
        self._recorder = None


class MemoryStoreTracer(FlowLensIntegration):
    """Instruments Memora's storage backends for visibility into memory operations."""

    def __init__(self) -> None:
        self._recorder: Optional[SessionRecorder] = None

    def get_name(self) -> str:
        return "memora_storage"

    def instrument(self, recorder: SessionRecorder) -> Any:
        self._recorder = recorder
        if not MEMORA_AVAILABLE:
            return None

        from memora.storage.base import StorageBackend as MemoraStorageBackend

        original_store = MemoraStorageBackend.store
        original_retrieve = MemoraStorageBackend.retrieve
        tracer = self

        async def traced_store(self_backend, item: MemoryItem) -> None:
            if tracer._recorder:
                tier = item.tier.value if hasattr(item, 'tier') and hasattr(item.tier, 'value') else str(getattr(item, 'tier', 'unknown'))
                tracer._recorder.record_memory_write(
                    key=getattr(item, 'id', None),
                    content=str(getattr(item, 'content', ''))[:200],
                    memory_tier=tier,
                    importance=getattr(item, 'importance', None),
                )
            return await original_store(self_backend, item)

        async def traced_retrieve(self_backend, query: StorageQuery) -> list[MemoryItem]:
            results = await original_retrieve(self_backend, query)
            if tracer._recorder:
                source = getattr(query, 'tier', None)
                if hasattr(source, 'value'):
                    source = source.value
                tracer._recorder.record_memory_read(
                    query=str(query)[:200],
                    results=[str(r)[:100] for r in results[:3]],
                )
            return results

        MemoraStorageBackend.store = traced_store
        MemoraStorageBackend.retrieve = traced_retrieve

        return self

    def uninstrument(self) -> None:
        self._recorder = None
