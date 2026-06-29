#!/usr/bin/env python3
"""
FlowLens Example: Simple Agent Recording

Records a single-agent run with reasoning, tool calls, and decisions.
Shows how to use the SessionRecorder to instrument any agent loop.
"""

import time
from flowlens.recorder import SessionRecorder


def run_simple_agent():
    print("=== FlowLens: Simple Agent Demo ===")

    with SessionRecorder(
        agent_id="simple_agent",
        agent_type="react",
        metadata={"description": "Simple demo agent"},
    ) as sr:
        sr.record_reasoning("I need to find information about AI safety", phase="planning")

        with sr.span("research_task", "action", {"topic": "AI safety"}):
            sr.record_reasoning("First, let me search for recent papers", phase="thinking")

            tc1 = sr.record_tool_call("web_search", {"query": "AI safety recent papers 2024"})
            time.sleep(0.1)
            sr.record_tool_result(tc1, {
                "results": [
                    {"title": "Paper 1", "relevance": 0.95},
                    {"title": "Paper 2", "relevance": 0.87},
                ]
            }, success=True, duration_ms=150.0)

            sr.record_reasoning("Found two relevant papers. Let me analyze them.", phase="analysis")

            sr.record_decision(
                options=[
                    {"paper": "Paper 1", "relevance": 0.95},
                    {"paper": "Paper 2", "relevance": 0.87},
                ],
                selected="Paper 1",
                confidence=0.85,
                reasoning="Paper 1 has higher relevance score",
            )

        sr.record_reasoning("The most relevant paper covers alignment techniques", phase="conclusion")
        sr.record_agent_output(
            "Based on my research, the key AI safety paper is Paper 1 which covers alignment techniques.",
            output_type="text",
        )

    print(f"Session recorded: {sr.session.session_id[:16]}...")
    print(f"Events: {sr.session.event_count}")
    print(f"Tool calls: {sr.session.tool_call_count}")
    print(f"Duration: {sr.session.duration_ms:.0f}ms")
    print("Done!")


if __name__ == "__main__":
    run_simple_agent()
