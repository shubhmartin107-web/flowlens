"""
FlowLens + Claude SDK integration example.

Demonstrates auto-instrumentation of Anthropic's Claude client.
Requires: pip install anthropic
"""

import os

from flowlens.integrations.claude import ClaudeIntegration
from flowlens.recorder import SessionRecorder
from flowlens.storage.sqlite import SQLiteStorage

STORAGE = SQLiteStorage(db_path="/tmp/flowlens_demo.db")


def main():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("  ANTHROPIC_API_KEY not set — running in demo mode (mock response)")
        print("  Set ANTHROPIC_API_KEY to use real Claude\n")

    import asyncio
    asyncio.get_event_loop().run_until_complete(STORAGE.initialize())

    integration = ClaudeIntegration()

    with SessionRecorder(
        agent_id="claude-researcher",
        agent_type="claude",
        storage=STORAGE,
    ) as sr:
        integration.instrument(sr)
        sr.record_reasoning("Starting Claude-powered research task", phase="init")

        if api_key:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            integration.wrap_client(client)

            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                messages=[
                    {
                        "role": "user",
                        "content": "What are the three most important principles of observability for AI agents?",
                    }
                ],
            )
        else:
            import time

            sr.record_llm_call(
                provider="claude",
                model="claude-sonnet-4-20250514",
                prompt="What are the three most important principles of observability for AI agents?",
            )
            time.sleep(0.1)
            sr.record_llm_result(
                model="claude-sonnet-4",
                provider="claude",
                response="1. Traceability: Every decision and tool call must be recorded\n"
                "2. Debuggability: Ability to replay and inspect past runs\n"
                "3. Reliability: Automated quality scoring and anomaly detection",
                prompt_tokens=25,
                completion_tokens=60,
                duration_ms=850,
            )

        sr.record_reasoning("Analysis complete. Logging findings and metrics.", phase="analysis")
        sr.record_decision(
            options=[
                {"name": "log_to_console", "description": "Print findings to stdout"},
                {"name": "save_to_database", "description": "Persist to SQLite"},
                {"name": "send_alert", "description": "Notify via webhook"},
            ],
            selected="save_to_database",
            confidence=0.95,
        )
        sr.record_tool_call(tool_name="save_findings", arguments={"format": "markdown", "destination": "docs/"})
        sr.record_tool_result(tool_call_id="tc_1", result="Findings saved successfully.", success=True)

    asyncio.get_event_loop().run_until_complete(STORAGE.save_session(sr.session))
    for span in sr.trace_tree.all_spans.values():
        asyncio.get_event_loop().run_until_complete(STORAGE.save_span(span))
    for event in sr.emitted_events:
        asyncio.get_event_loop().run_until_complete(STORAGE.save_event(event))

    print(f"  Session recorded: {sr.session.session_id[:16]}...")
    print(f"  Events: {sr.session.event_count}")
    print(f"  LLM calls: {sum(1 for e in sr.emitted_events if e.event_type.value == 'llm_call')}")
    print(f"  Tool calls: {sum(1 for e in sr.emitted_events if e.event_type.value == 'tool_call')}")
    print(f"  Decisions: {sum(1 for e in sr.emitted_events if e.event_type.value == 'decision')}")

    print("\n  ✓ Claude integration example complete!")


if __name__ == "__main__":
    main()
