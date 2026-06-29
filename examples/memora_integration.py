#!/usr/bin/env python3
"""
FlowLens Example: Memora Integration

Demonstrates using FlowLens to trace memory operations in a Memora-powered agent.
Requires `pip install memora` and a configured LLM API key.

This example shows:
1. Instrumenting MemoraAgent with FlowLens
2. Tracing memory observe/remember calls
3. Viewing memory tier transitions in the dashboard
"""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flowlens.integrations.memora import MEMORA_AVAILABLE, MemoraTracer
from flowlens.recorder import SessionRecorder


async def run_memora_demo():
    print("=== FlowLens + Memora Integration Demo ===")
    print()

    if not MEMORA_AVAILABLE:
        print("⚠️  Memora not installed. Install with: pip install memora")
        print("   Falling back to manual memory tracing demonstration.\n")
        _demo_manual_memory_tracing()
        return

    from memora.agent.base import MemoraAgent
    from memora.config import MemoraConfig

    config = MemoraConfig(
        sqlite_path=":memory:",
        llm_provider=os.getenv("MEMORA_LLM_PROVIDER", "none"),
    )

    with SessionRecorder(
        agent_id="memora_agent",
        agent_type="memora",
        metadata={"memora_version": "0.1.0"},
    ) as sr:
        tracer = MemoraTracer()
        tracer.instrument(sr)
        print("  ✓ MemoraAgent instrumented with FlowLens")

        agent = MemoraAgent(
            agent_id="demo_agent",
            config=config,
        )

        sr.record_reasoning("Starting Memora-powered research session", phase="init")

        observation = await agent.observe(
            content="The user wants to know about retrieval-augmented generation (RAG) techniques",
            source="user_input",
            importance=0.8,
        )
        print(f"  ✓ Observed: 'RAG techniques' → memory ID: {observation.id[:16]}...")
        sr.record_reasoning("Important observation about RAG, stored with high importance", phase="memory")

        await agent.episode_complete()
        sr.record_reasoning("Episode complete, memories promoted to episodic tier", phase="memory")

        observation2 = await agent.observe(
            content="RAG combines retrieval with generation for better factual accuracy",
            source="research",
            importance=0.6,
        )
        print(f"  ✓ Observed: 'RAG combines...' → memory ID: {observation2.id[:16]}...")

        await agent.episode_complete()

        sr.record_reasoning("Now retrieving memories about RAG", phase="retrieval")
        results = await agent.remember(
            query="What does the agent know about RAG?",
            top_k=5,
        )
        print(f"  ✓ Retrieved {len(results)} memories about RAG")

        for r in results:
            sr.record_memory_read(
                key=r.id,
                query="RAG techniques",
                results=r.content[:100],
            )

        await agent.store_fact(
            subject="RAG",
            predicate="improves",
            object_val="factual accuracy in LLM outputs",
            importance=0.9,
        )
        sr.record_reasoning("Stored structured fact: RAG improves factual accuracy", phase="memory_write")
        print("  ✓ Stored structured fact about RAG")

        context = await agent.get_context("What are the benefits of RAG?")
        print(f"  ✓ Got context ({len(context)} chars): {context[:80]}...")

        sr.record_agent_output(
            f"Session complete. Memory trace recorded with {len(results)} retrievals.",
            output_type="text",
        )

    print(f"\nSession recorded: {sr.session.session_id[:16]}...")
    print(f"Events: {sr.session.event_count}")
    print(f"Memory reads: {sum(1 for e in sr.emitted_events if e.event_type.value == 'memory_read')}")

    tracer.uninstrument()
    print("  ✓ MemoraAgent uninstrumented")


def _demo_manual_memory_tracing():
    """Show manual memory tracing without Memora installed."""
    with SessionRecorder(
        agent_id="manual_memory_demo",
        agent_type="custom",
    ) as sr:
        sr.record_reasoning("Demonstrating manual memory tracing", phase="setup")

        sr.record_memory_write(
            key="user_query",
            content="What is RAG?",
            tier="working",
            importance=0.8,
        )

        sr.record_memory_write(
            key="rag_definition",
            content="Retrieval-Augmented Generation: combines retrieval with generation",
            tier="episodic",
            importance=0.6,
        )

        sr.record_memory_read(
            query="What is RAG?",
            results=["Retrieval-Augmented Generation: combines retrieval with generation"],
        )

        sr.record_reasoning("Memory operations traced successfully", phase="completion")

    print(f"  ✓ Manual memory tracing session: {sr.session.session_id[:16]}...")
    print(f"  ✓ Events: {sr.session.event_count}")
    print()
    print("  Connect to Memora:")
    print("    from flowlens.integrations.memora import MemoraTracer")
    print("    tracer = MemoraTracer()")
    print("    tracer.instrument(session_recorder)")
    print("    # Now all MemoraAgent calls are automatically traced")


if __name__ == "__main__":
    asyncio.run(run_memora_demo())
