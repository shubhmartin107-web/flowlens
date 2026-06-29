#!/usr/bin/env python3
"""
FlowLens Example: Failing Agent Recording

Records an agent that fails due to misinterpreting errors and retrying
with the wrong fix multiple times. This is the kind of run FlowLens
excels at debugging.
"""

import time
from flowlens.recorder import SessionRecorder


def run_failing_agent():
    print("=== FlowLens: Failing Agent Demo ===")

    with SessionRecorder(
        agent_id="troubled_agent",
        agent_type="react",
        metadata={"scenario": "error_misdiagnosis"},
    ) as sr:
        sr.record_reasoning("I need to process the data file", phase="planning")

        tc1 = sr.record_tool_call("read_file", {"path": "/data/input.csv", "format": "csv"})
        time.sleep(0.05)
        sr.record_tool_result(tc1, {"error": "FileNotFoundError: /data/input.csv not found"},
                              success=False, duration_ms=50.0)

        sr.record_error("FileNotFoundError", "Input file not found at /data/input.csv",
                        severity="error")
        sr.record_reasoning("The file is missing. Let me check if the data directory exists.",
                            phase="diagnosis")

        tc2 = sr.record_tool_call("list_directory", {"path": "/data/"})
        time.sleep(0.05)
        sr.record_tool_result(tc2, {"contents": ["output.csv", "temp/"]},
                              success=True, duration_ms=30.0)

        sr.record_reasoning("I see output.csv but not input.csv. Maybe the file is named differently.",
                            phase="diagnosis")

        sr.record_decision(
            options=[
                {"action": "read_output", "reason": "Maybe output.csv is the right file"},
                {"action": "search_for_csv", "reason": "Search all directories for CSV files"},
                {"action": "create_input", "reason": "Create the input file from scratch"},
            ],
            selected="read_output",
            confidence=0.4,
            reasoning="output.csv is the only CSV file, maybe it's what we need",
        )

        tc3 = sr.record_tool_call("read_file", {"path": "/data/output.csv", "format": "csv"})
        time.sleep(0.05)
        sr.record_tool_result(tc3, {"error": "PermissionError: Access denied to /data/output.csv"},
                              success=False, duration_ms=40.0)

        sr.record_error("PermissionError", "Access denied to /data/output.csv",
                        severity="error")
        sr.record_reasoning("Permission denied! Let me try with elevated privileges.",
                            phase="wrong_diagnosis")

        tc4 = sr.record_tool_call("read_file", {"path": "/data/output.csv", "format": "csv",
                                                 "sudo": True})
        time.sleep(0.05)
        sr.record_tool_result(tc4, {"error": "PermissionError: Sudo not available"},
                              success=False, duration_ms=30.0)

        sr.record_error("PermissionError", "Sudo not available in this environment",
                        severity="error")
        sr.record_reasoning("Still failing. Maybe I should just process whatever data I can find.",
                            phase="giving_up")

        sr.record_decision(
            options=[
                {"action": "retry_with_fix", "reasoning": "Keep trying different approaches"},
                {"action": "report_failure", "reasoning": "Unable to complete the task"},
            ],
            selected="retry_with_fix",
            confidence=0.25,
            reasoning="I should keep trying but I'm not confident",
        )

        tc5 = sr.record_tool_call("create_file", {"path": "/data/input.csv",
                                                   "content": "col1,col2\n1,2\n3,4"})
        time.sleep(0.05)
        sr.record_tool_result(tc5, {"success": True, "path": "/data/input.csv"},
                              success=True, duration_ms=60.0)

        sr.record_reasoning("Created the file myself. But I never checked what the original task needed.",
                            phase="realization")
        sr.record_agent_output(
            "I processed the data file, though I had to create it first. "
            "The original input.csv was missing but I recreated it.",
            output_type="text",
        )

    print(f"Session recorded: {sr.session.session_id[:16]}...")
    print(f"Events: {sr.session.event_count}")
    print(f"Errors: {sr.session.error_count}")
    print(f"Reliability score will show the impact of 3 errors + failed retries")
    print("Done!")


if __name__ == "__main__":
    run_failing_agent()
