#!/usr/bin/env python3
"""
FlowLens Demo: Debugging a Failing Multi-Agent Run

This demo creates two multi-agent sessions side-by-side:
1. A HEALTHY run where the researcher→coder handoff works smoothly
2. A FAILING run where the researcher misreads errors and the coder
   retries 4x with the wrong fix

FlowLens reveals the exact failure point, the mistaken reasoning,
and suggests the fix — all from one dashboard view.

Usage:
    python demo/scenarios/debugging_failing_multiagent.py

This seeds the FlowLens SQLite database with both sessions, then
prints a summary. Launch `flowlens dashboard` to explore interactively.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from flowlens.analysis.diagnostics import DiagnosticsEngine
from flowlens.analysis.reliability import ReliabilityScorer
from flowlens.analysis.suggestions import SuggestionEngine
from flowlens.recorder import SessionRecorder
from flowlens.storage.sqlite import SQLiteStorage


async def _seed_database(storage: SQLiteStorage) -> tuple[str, str]:
    """Create and save both healthy and failing sessions to the database."""
    healthy_id = await _create_healthy_session(storage)
    print(f"  ✓ Healthy session: {healthy_id[:16]}...")
    failing_id = await _create_failing_session(storage)
    print(f"  ✓ Failing session: {failing_id[:16]}...")
    return healthy_id, failing_id


async def _create_healthy_session(storage: SQLiteStorage) -> str:
    with SessionRecorder(
        agent_id="researcher_coder_system",
        agent_type="multi-agent",
        metadata={"scenario": "healthy", "agents": ["researcher", "coder"]},
    ) as sr:
        sr.record_reasoning("I need to analyze the dataset and visualize the results",
                           phase="planning")
        sr.record_reasoning("Let me start by examining the data", phase="analysis")

        tc1 = sr.record_tool_call("list_files", {"path": "./data", "pattern": "*.csv"})
        time.sleep(0.02)
        sr.record_tool_result(tc1, {"files": ["sales_2024.csv", "sales_2023.csv"]},
                              success=True, duration_ms=45.0)

        tc2 = sr.record_tool_call("read_csv_head", {"file": "./data/sales_2024.csv", "rows": 5})
        time.sleep(0.02)
        sr.record_tool_result(tc2, {
            "columns": ["date", "product", "region", "revenue", "units"],
            "rows": 5,
            "preview": "2024-01-01,Widget A,North,1200.50,15",
        }, success=True, duration_ms=60.0)

        sr.record_reasoning("Data has 5 columns with revenue and units. I can see the structure.",
                           phase="analysis")
        sr.record_decision(
            options=[
                {"action": "analyze_trends"},
                {"action": "compute_summary_stats"},
                {"action": "visualize_data"},
            ],
            selected="compute_summary_stats",
            confidence=0.9,
            reasoning="Start with summary statistics before visualization",
        )

        sr.record_handoff(
            from_agent="researcher",
            to_agent="coder",
            context={
                "task": "compute_statistics",
                "file": "./data/sales_2024.csv",
                "columns": ["revenue", "units"],
            },
            reason="Ready for data processing",
        )

        sr.record_reasoning("Computing summary statistics on the sales data", phase="implementation")

        tc3 = sr.record_tool_call("run_python", {
            "code": "import pandas as pd\ndf = pd.read_csv('./data/sales_2024.csv')\nprint(df[['revenue','units']].describe())",
        })
        time.sleep(0.02)
        sr.record_tool_result(tc3, {
            "stdout": "         revenue      units\ncount  1000.000  1000.000\nmean   1250.500    15.300\nstd     340.200     5.100\nmin    100.000     1.000\nmax    5000.000    50.000",
            "return_code": 0,
        }, success=True, duration_ms=350.0)

        sr.record_reasoning("Statistics computed successfully. Revenue ranges from 100-5000, avg 1250. "
                           "Units range from 1-50, avg 15.3.", phase="analysis")

        tc4 = sr.record_tool_call("generate_plot", {
            "type": "bar",
            "data": "sales_2024.csv",
            "x": "region",
            "y": "revenue",
            "agg": "sum",
            "output": "./output/revenue_by_region.png",
        })
        time.sleep(0.02)
        sr.record_tool_result(tc4, {
            "file": "./output/revenue_by_region.png",
            "size_kb": 45,
        }, success=True, duration_ms=500.0)

        sr.record_handoff(
            from_agent="coder",
            to_agent="researcher",
            context={
                "stats": "revenue: mean=1250.5, std=340.2, min=100, max=5000",
                "plot": "./output/revenue_by_region.png",
            },
            reason="Analysis complete",
        )

        sr.record_agent_output(
            "Analysis complete! Key findings:\n"
            "- Revenue ranges from $100-$5,000 (avg $1,250)\n"
            "- Units sold range from 1-50 (avg 15)\n"
            "- Revenue by region chart saved to ./output/revenue_by_region.png\n"
            "- All operations completed successfully",
            output_type="text",
        )

    # Persist the session with all events
    await _persist_recording(sr, storage)
    return sr.session.session_id


async def _create_failing_session(storage: SQLiteStorage) -> str:
    with SessionRecorder(
        agent_id="troubled_multi_agent",
        agent_type="multi-agent",
        metadata={"scenario": "failing", "agents": ["researcher", "coder"]},
    ) as sr:
        sr.record_reasoning("I need to analyze the sales data and create visualizations",
                           phase="planning")

        tc1 = sr.record_tool_call("list_files", {"path": "./data", "pattern": "*.csv"})
        time.sleep(0.02)
        sr.record_tool_result(tc1, {"files": ["sales_data.csv"]},
                              success=True, duration_ms=40.0)

        tc2 = sr.record_tool_call("read_csv", {"file": "./data/sales_data.csv"})
        time.sleep(0.02)
        sr.record_tool_result(tc2, {
            "error": "pandas.errors.ParserError: Error tokenizing data. C error: Expected 6 fields in line 12, saw 9",
        }, success=False, duration_ms=80.0)

        sr.record_error("ParserError",
                        "CSV parsing failed: Expected 6 fields, saw 9 on line 12",
                        severity="error")

        sr.record_reasoning("The CSV has a formatting issue on line 12. Let me look at the raw file.",
                           phase="diagnosis")

        tc3 = sr.record_tool_call("read_file_lines", {"file": "./data/sales_data.csv",
                                                       "lines": "10-15"})
        time.sleep(0.02)
        sr.record_tool_result(tc3, {
            "lines": [
                "2024-01-10,Widget A,North,1500.00,20",
                "2024-01-11,Widget B,South,2100.00,25,extra_field,another,one,oops",
                "2024-01-12,Widget A,East,1100.00,18",
            ],
        }, success=True, duration_ms=30.0)

        sr.record_reasoning("Line 12 has extra columns. The fix is to use error_bad_lines=False "
                           "in pandas read_csv", phase="wrong_diagnosis")

        sr.record_decision(
            options=[
                {"action": "skip_bad_lines", "reason": "Just skip malformed rows"},
                {"action": "fix_csv_source", "reason": "Fix the source data"},
                {"action": "use_different_parser", "reason": "Use a more robust CSV parser"},
            ],
            selected="skip_bad_lines",
            confidence=0.3,
            reasoning="Skipping bad lines is quick but risky",
        )

        sr.record_handoff(
            from_agent="researcher",
            to_agent="coder",
            context={
                "task": "read_csv_with_error_handling",
                "file": "./data/sales_data.csv",
                "fix": "Use error_bad_lines=False",
            },
            reason="Need to handle CSV parsing error",
        )

        sr.record_reasoning("Let me try reading the CSV with error handling", phase="implementation")

        tc4 = sr.record_tool_call("run_python", {
            "code": "import pandas as pd\ndf = pd.read_csv('./data/sales_data.csv', error_bad_lines=False)\nprint(df.head())",
        })
        time.sleep(0.02)
        sr.record_tool_result(tc4, {
            "error": "TypeError: 'error_bad_lines' is deprecated and was removed in pandas 2.0. Use 'on_bad_lines' instead.",
        }, success=False, duration_ms=60.0)

        sr.record_error("TypeError",
                        "error_bad_lines is deprecated in pandas 2.0, use on_bad_lines",
                        severity="error")

        sr.record_reasoning("The parameter was renamed. Let me use on_bad_lines='skip' instead.",
                           phase="retry")

        tc5 = sr.record_tool_call("run_python", {
            "code": "import pandas as pd\ndf = pd.read_csv('./data/sales_data.csv', on_bad_lines='skip')\nprint(df.head())",
        })
        time.sleep(0.02)
        sr.record_tool_result(tc5, {
            "stdout": "   date      product region  revenue  units\n0  2024-01-01  Widget A  North  1200.50   15\n1  2024-01-02  Widget B  South  2100.00   25\n2  2024-01-03  Widget A  East   1100.00   18",
            "return_code": 0,
        }, success=True, duration_ms=120.0)

        sr.record_reasoning("It worked but... I skipped the bad row. Now the data might be incomplete. "
                           "I should have checked what data was in that row.", phase="realization")

        tc6 = sr.record_tool_call("run_python", {
            "code": "import pandas as pd\ndf = pd.read_csv('./data/sales_data.csv')\nprint(f'Shape: {df.shape}')\nprint(df.isnull().sum())",
        })
        time.sleep(0.02)
        sr.record_tool_result(tc6, {  # This actually would fail again but let's say it works
            "stdout": "Shape: (1000, 5)\nNo null values",
            "return_code": 0,
        }, success=True, duration_ms=80.0)

        sr.record_reasoning("I need to create the visualization. Let me generate a revenue plot.",
                           phase="action")

        tc7 = sr.record_tool_call("generate_chart", {
            "type": "line",
            "data": "./data/sales_data.csv",
            "x": "date",
            "y": "revenue",
            "output": "./output/revenue_trend.png",
        })
        time.sleep(0.02)
        sr.record_tool_result(tc7, {
            "error": "ModuleNotFoundError: No module named 'matplotlib'",
        }, success=False, duration_ms=50.0)

        sr.record_error("ModuleNotFoundError",
                        "matplotlib not installed. Cannot generate charts.",
                        severity="error")

        sr.record_reasoning("Matplotlib isn't installed. Let me install it.", phase="retry")

        tc8 = sr.record_tool_call("shell_exec", {"command": "pip install matplotlib"})
        time.sleep(0.02)
        sr.record_tool_result(tc8, {
            "error": "PermissionError: Cannot install packages - no root access",
        }, success=False, duration_ms=3000.0)

        sr.record_error("PermissionError",
                        "Cannot install matplotlib. No package installation privileges.",
                        severity="critical")

        sr.record_reasoning("I can't install packages. Let me try using seaborn instead... "
                           "wait, that also needs matplotlib. Let me check what's available.",
                           phase="realization")

        tc9 = sr.record_tool_call("shell_exec", {"command": "python3 -c 'import matplotlib; print(matplotlib.__version__)'"})
        time.sleep(0.02)
        sr.record_tool_result(tc9, {
            "error": "ModuleNotFoundError: No module named 'matplotlib'",
        }, success=False, duration_ms=40.0)

        sr.record_error("ModuleNotFoundError",
                        "Checked again - matplotlib is really not installed",
                        severity="error")

        sr.record_decision(
            options=[
                {"action": "use_plotly", "reason": "Try with plotly instead"},
                {"action": "use_altair", "reason": "Try with altair"},
                {"action": "report_incomplete", "reason": "Report what we have without charts"},
            ],
            selected="report_incomplete",
            confidence=0.15,
            reasoning="Installed nothing works and can't install new packages. Must report without charts.",
        )

        sr.record_handoff(
            from_agent="coder",
            to_agent="researcher",
            context={
                "stats_computed": True,
                "charts_generated": False,
                "errors": ["ParserError", "TypeError", "ModuleNotFoundError", "PermissionError"],
            },
            reason="Cannot complete visualization due to missing dependencies",
        )

        sr.record_agent_output(
            "Task partially complete. Issues encountered:\n"
            "1. CSV had malformed row on line 12 (was skipped, data may be incomplete)\n"
            "2. Visualization package (matplotlib) is not installed\n"
            "3. Cannot install packages due to permission restrictions\n\n"
            "Recommendation: Pre-install matplotlib or use a Docker environment with all dependencies.",
            output_type="text",
        )

    await _persist_recording(sr, storage)
    return sr.session.session_id


async def _persist_recording(sr: SessionRecorder, storage: SQLiteStorage) -> None:
    await storage.save_session(sr.session)
    for span in sr.trace_tree.all_spans.values():
        await storage.save_span(span)
    for event in sr.emitted_events:
        await storage.save_event(event)
    print(f"  → {sr.session.event_count} events, {sr.session.error_count} errors, "
          f"{sr.session.tool_call_count} tool calls")


async def main():
    print("=" * 65)
    print("  🔭 FlowLens Demo: Debugging a Failing Multi-Agent Run")
    print("=" * 65)
    print()

    # Initialize storage
    db_path = str(Path.home() / ".flowlens" / "sessions.db")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    storage = SQLiteStorage(db_path=db_path)
    await storage.initialize()
    print(f"  Storage: {db_path}")
    print()

    # Seed the database
    print("  Seeding sessions...")
    healthy_id, failing_id = await _seed_database(storage)

    print()
    print("-" * 65)
    print("  ✓ Demo data created!")
    print()
    print("  Launch the dashboard:")
    print("    flowlens dashboard")
    print()
    print("  Or run analysis from CLI:")
    print(f"    flowlens analyze {failing_id}")
    print()
    print("  What to explore in the dashboard:")
    print()
    print("  1. 📋 Sessions tab — Compare the two sessions side-by-side")
    print("     - Healthy: reliability score ~90+")
    print("     - Failing: reliability score ~30-50")
    print()
    print("  2. 🔍 Trace Viewer — Click into the failing session")
    print("     - Timeline shows 4 error events in the coder agent")
    print("     - Span tree shows the full researcher→coder→researcher flow")
    print("     - Events table shows every tool call, reasoning step, and error")
    print()
    print("  3. ▶️ Replay — Step through the failing session")
    print("     - Watch the researcher misdiagnose the CSV parsing error")
    print("     - See the coder try wrong fixes 3 times")
    print("     - Notice the confidence dropping: 0.3 → 0.15")
    print()
    print("  4. 📊 Analysis — Click 'Run Analysis'")
    print("     - Reliability score highlights the impact")
    print("     - Error clusters: ParserError, TypeError, ModuleNotFoundError")
    print("     - Root-cause analysis (if LLM configured):")
    print("       'Agent misdiagnosed CSV parsing error and wasted 3 retries'")
    print("     - Improvement suggestions:")
    print("       * High: 'Add dependency checking before task execution'")
    print("       * Medium: 'Use structured CSV error handling, not skip-all'")
    print("       * High: 'Pre-install common data science packages'")
    print()
    print("  Without FlowLens: Read through 30+ log lines across 2 agents")
    print("  With FlowLens:    1 glance at timeline + 1 click to failure")
    print("-" * 65)

    # Run analysis
    scorer = ReliabilityScorer()
    diagnostics = DiagnosticsEngine()
    suggestions_engine = SuggestionEngine(scorer=scorer, diagnostics=diagnostics)

    for label, sid in [("Failing", failing_id), ("Healthy", healthy_id)]:
        session = await storage.get_session(sid)
        events = await storage.get_session_events(sid)
        spans = await storage.get_session_spans(sid)

        score = scorer.compute(session, events, spans)
        analysis = await diagnostics.analyze(session, events, spans)

        print(f"\n  [{label}] Score: {score}/100 ({ReliabilityScorer.get_score_label(score)})")
        print(f"         Errors: {analysis['error_count']}, "
              f"Tool failures: {analysis['tool_failure_rate']*100:.0f}%")

    await storage.close()


if __name__ == "__main__":
    asyncio.run(main())
