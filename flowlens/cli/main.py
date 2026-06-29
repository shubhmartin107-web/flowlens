from __future__ import annotations

import asyncio
import sys
from typing import Optional

from rich.console import Console
from rich.table import Table

from flowlens.analysis.diagnostics import DiagnosticsEngine
from flowlens.analysis.reliability import ReliabilityScorer
from flowlens.analysis.suggestions import SuggestionEngine
from flowlens.config import FlowLensConfig
from flowlens.dashboard import launch
from flowlens.llm.base import ProviderChain
from flowlens.storage.sqlite import SQLiteStorage

console = Console()


async def cmd_list(config: FlowLensConfig, args: list[str]) -> None:
    storage = SQLiteStorage(db_path=config.storage.sqlite_path)
    await storage.initialize()

    status = args[0] if args else None
    sessions = await storage.list_sessions(limit=100, status=status)

    if not sessions:
        console.print("[yellow]No sessions found.[/yellow]")
        return

    table = Table(title=f"Sessions ({len(sessions)})")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Agent", style="magenta")
    table.add_column("Type")
    table.add_column("Status")
    table.add_column("Events")
    table.add_column("Errors")
    table.add_column("Duration")
    table.add_column("Reliability")

    for s in sessions:
        sid = s.session_id[:12]
        dur = f"{s.duration_ms:.0f}ms" if s.duration_ms else "-"
        rel = f"{s.reliability_score}" if s.reliability_score else "-"
        table.add_row(sid, s.agent_id, s.agent_type, s.status.value,
                      str(s.event_count), str(s.error_count), dur, rel)

    console.print(table)


async def cmd_analyze(config: FlowLensConfig, args: list[str]) -> None:
    if not args:
        console.print("[red]Usage: flowlens analyze <session_id>[/red]")
        return

    session_id = args[0]
    storage = SQLiteStorage(db_path=config.storage.sqlite_path)
    await storage.initialize()

    session = await storage.get_session(session_id)
    if not session:
        console.print(f"[red]Session not found: {session_id}[/red]")
        return

    events = await storage.get_session_events(session_id)
    spans = await storage.get_session_spans(session_id)

    console.print(f"\n[bold]Analyzing session:[/bold] {session_id[:16]}...")
    console.print(f"Agent: {session.metadata.agent_id} | "
                  f"Status: {session.status.value} | "
                  f"Events: {len(events)} | "
                  f"Errors: {session.error_count}")

    scorer = ReliabilityScorer()
    score = scorer.compute(session, events, spans)
    label = ReliabilityScorer.get_score_label(score)
    console.print(f"\n[bold]Reliability Score: {score}/100 ({label})[/bold]")

    anomalies = ReliabilityScorer.get_anomalies(events, spans, config.analysis.anomaly_threshold)
    if anomalies:
        console.print(f"\n[bold]Anomalies ({len(anomalies)}):[/bold]")
        for a in anomalies[:5]:
            console.print(f"  • {a['type']}: {a.get('name', a.get('error_type', ''))}")

    llm_chain = ProviderChain.from_config(
        primary=config.analysis.llm_provider,
        api_key=config.analysis.api_key,
        model=config.analysis.llm_model,
    )

    if config.analysis.llm_provider != "none":
        diagnostics = DiagnosticsEngine(llm_chain=llm_chain)
        suggestions = SuggestionEngine(scorer=scorer, diagnostics=diagnostics, llm_chain=llm_chain)

        console.print("\n[bold]Running LLM-powered diagnostics...[/bold]")
        diagnoses = await diagnostics.analyze(session, events, spans)
        sug_list = await suggestions.generate(session, events, spans, diagnoses)

        if diagnoses.get("llm_rca"):
            console.print(f"\n[bold]Root Cause Analysis:[/bold]\n{diagnoses['llm_rca']}")

        if sug_list:
            console.print(f"\n[bold]Improvement Suggestions ({len(sug_list)}):[/bold]")
            for s in sug_list:
                console.print(f"\n[bold]{s['title']}[/bold] ({s['priority']})")
                console.print(f"  Issue: {s['issue']}")
                console.print(f"  Fix: {s['fix']}")
    else:
        console.print("\n[yellow]Set FLOWLENS_LLM_PROVIDER and FLOWLENS_LLM_API_KEY for LLM-powered analysis[/yellow]")

    await storage.close()


async def cmd_export(config: FlowLensConfig, args: list[str]) -> None:
    if not args:
        console.print("[red]Usage: flowlens export <session_id>[/red]")
        return

    session_id = args[0]
    storage = SQLiteStorage(db_path=config.storage.sqlite_path)
    await storage.initialize()

    session = await storage.get_session(session_id)
    if not session:
        console.print(f"[red]Session not found: {session_id}[/red]")
        return

    events = await storage.get_session_events(session_id)
    spans = await storage.get_session_spans(session_id)

    import json
    output = {
        "session": session.model_dump(mode="json"),
        "spans": [s.model_dump(mode="json") for s in spans],
        "events": [e.model_dump(mode="json") for e in events],
    }

    path = f"flowlens_export_{session_id[:12]}.json"
    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    console.print(f"[green]Session exported to {path}[/green]")
    await storage.close()


def cli() -> None:
    config = FlowLensConfig.from_env()

    if len(sys.argv) < 2:
        console.print("[bold]FlowLens[/bold] — Agent Observability Platform")
        console.print()
        console.print("Usage:")
        console.print("  flowlens dashboard              Launch the Gradio dashboard")
        console.print("  flowlens api                    Launch the FastAPI server")
        console.print("  flowlens list [status]          List sessions")
        console.print("  flowlens analyze <session_id>   Analyze a session")
        console.print("  flowlens export <session_id>    Export session to JSON")
        return

    cmd = sys.argv[1]
    args = sys.argv[2:]

    if cmd == "dashboard":
        launch(config)
    elif cmd == "api":
        from flowlens.api.server import serve
        serve(config)
    elif cmd == "list":
        asyncio.run(cmd_list(config, args))
    elif cmd == "analyze":
        asyncio.run(cmd_analyze(config, args))
    elif cmd == "export":
        asyncio.run(cmd_export(config, args))
    else:
        console.print(f"[red]Unknown command: {cmd}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    cli()
