#!/usr/bin/env python3
"""
FlowLens Example: Multi-Agent Recording

Records a multi-agent workflow with handoffs between a researcher
agent and a coder agent.
"""

import time
from flowlens.recorder import SessionRecorder


def run_multi_agent():
    print("=== FlowLens: Multi-Agent Demo ===")

    with SessionRecorder(
        agent_id="multi_agent_system",
        agent_type="multi-agent",
        metadata={"agents": ["researcher", "coder"]},
    ) as sr:
        # Phase 1: Researcher works
        sr.record_reasoning("I need to research the problem first", phase="planning")

        with sr.span("research_phase", "action"):
            tc1 = sr.record_tool_call("search_knowledge", {"query": "solution approach"})
            time.sleep(0.05)
            sr.record_tool_result(tc1, {"answer": "Use a divide-and-conquer approach"},
                                  success=True, duration_ms=80.0)

            sr.record_decision(
                options=[{"approach": "divide-conquer"}, {"approach": "brute-force"}],
                selected="divide-conquer",
                confidence=0.9,
                reasoning="More efficient for large inputs",
            )

        # Handoff to coder
        sr.record_handoff(
            from_agent="researcher",
            to_agent="coder",
            context={"approach": "divide-conquer", "spec": "Implement sorting"},
            reason="Research complete, ready for implementation",
        )

        # Phase 2: Coder works
        sr.record_reasoning("Implementing the divide-and-conquer algorithm", phase="implementation")

        with sr.span("implementation_phase", "action", {"algorithm": "merge_sort"}):
            tc2 = sr.record_tool_call("write_code", {
                "language": "python",
                "task": "implement merge sort",
            })
            time.sleep(0.05)
            sr.record_tool_result(tc2, {
                "files": ["sort.py"],
                "lines": 45,
            }, success=True, duration_ms=200.0)

            sr.record_reasoning("Code written, now testing", phase="testing")

            tc3 = sr.record_tool_call("run_tests", {"file": "sort.py"})
            time.sleep(0.05)
            sr.record_tool_result(tc3, {"passed": 10, "failed": 0, "coverage": 0.95},
                                  success=True, duration_ms=300.0)

            sr.record_decision(
                options=[{"action": "deploy", "confidence": 0.95}, {"action": "review", "confidence": 0.8}],
                selected="deploy",
                confidence=0.95,
                reasoning="All tests pass with 95% coverage",
            )

        # Handoff back to researcher
        sr.record_handoff(
            from_agent="coder",
            to_agent="researcher",
            context={"result": "Implementation complete", "test_results": "10/10 passed"},
            reason="Implementation done, reporting results",
        )

        sr.record_agent_output(
            "Task complete! The divide-and-conquer approach was implemented successfully. "
            "All 10 tests passed with 95% code coverage.",
            output_type="text",
        )

    print(f"Session recorded: {sr.session.session_id[:16]}...")
    print(f"Events: {sr.session.event_count}")
    print(f"Handoffs: {sr.session.handoff_count}")
    print(f"Tool calls: {sr.session.tool_call_count}")
    print("Done!")


if __name__ == "__main__":
    run_multi_agent()
