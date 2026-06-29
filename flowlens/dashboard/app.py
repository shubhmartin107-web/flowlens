from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Any, Optional

import gradio as gr
import plotly.graph_objects as go

from flowlens.analysis.diagnostics import DiagnosticsEngine
from flowlens.analysis.reliability import ReliabilityScorer
from flowlens.analysis.suggestions import SuggestionEngine
from flowlens.config import FlowLensConfig
from flowlens.dashboard.metrics import build_metrics_html
from flowlens.dashboard.replay_controls import format_replay_state, get_replay_markdown
from flowlens.dashboard.timeline import (
    build_error_chart,
    build_event_timeline,
    build_reliability_gauge,
    build_span_duration_chart,
    build_timeline_figure,
)
from flowlens.dashboard.trace_viewer import (
    format_events_table,
    format_trace_tree,
    get_stats_summary,
)
from flowlens.llm.base import ProviderChain
from flowlens.replay.engine import ReplayEngine
from flowlens.storage.base import StorageBackend
from flowlens.storage.sqlite import SQLiteStorage

_engine: Optional[ReplayEngine] = None
_storage: Optional[StorageBackend] = None


def _get_storage(config: Optional[FlowLensConfig] = None) -> StorageBackend:
    global _storage
    if _storage is None:
        cfg = config or FlowLensConfig()
        _storage = SQLiteStorage(db_path=cfg.storage.sqlite_path)
        asyncio.get_event_loop().run_until_complete(_storage.initialize())
    return _storage


def _get_engine(config: Optional[FlowLensConfig] = None) -> ReplayEngine:
    global _engine
    if _engine is None:
        _engine = ReplayEngine(_get_storage(config))
    return _engine


def build_app(config: Optional[FlowLensConfig] = None) -> gr.Blocks:
    cfg = config or FlowLensConfig()
    storage = _get_storage(cfg)
    engine = _get_engine(cfg)

    asyncio.get_event_loop().run_until_complete(storage.initialize())

    scorer = ReliabilityScorer()
    llm_chain = ProviderChain.from_config(
        primary=cfg.analysis.llm_provider,
        api_key=cfg.analysis.api_key,
        model=cfg.analysis.llm_model,
    )
    diagnostics = DiagnosticsEngine(llm_chain=llm_chain if cfg.analysis.llm_provider != "none" else None)
    suggestions = SuggestionEngine(
        scorer=scorer,
        diagnostics=diagnostics,
        llm_chain=llm_chain if cfg.analysis.llm_provider != "none" else None,
    )

    _current_session_id: list[str] = [""]
    _current_events: list[Any] = []
    _current_spans: list[Any] = []
    _current_session: list[Any] = [None]

    def _require_session(session_id: str) -> bool:
        return bool(session_id and session_id != "")

    # ---- Page: Session List ----

    async def list_sessions_fn(status_filter: str = "all", limit: int = 20,
                                tag_filter: str = "", search_query: str = "") -> tuple[list[list], str, int]:
        status = status_filter if status_filter != "all" else None
        tags = [t.strip() for t in tag_filter.split(",") if t.strip()] if tag_filter else None
        search = search_query.strip() or None
        sessions = await storage.list_sessions(limit=limit, status=status, tags=tags, search=search)
        total = await storage.count_sessions(status=status, tags=tags, search=search)

        headers = ["ID", "Agent", "Type", "Status", "Events", "Errors", "Duration", "Reliability", "Tags"]
        rows = []
        for s in sessions:
            session_id_short = s.session_id[:12]
            dur = f"{s.duration_ms:.0f}ms" if s.duration_ms else "-"
            rel = f"{s.reliability_score}/100" if s.reliability_score else "-"
            tags = ", ".join(s.tags[:3]) if s.tags else "-"
            rows.append([session_id_short, s.agent_id, s.agent_type, s.status.value,
                        s.event_count, s.error_count, dur, rel, tags])

        info = f"Total: {total} sessions"
        return rows, info, total

    def view_session(session_id: str, evt: gr.EventData) -> tuple:
        """Load full session data and switch to trace tab."""
        session_id_short = session_id[:12]

        async def load():
            session = await storage.get_session(session_id_short)
            if not session:
                return "", [], [], [], go.Figure(), go.Figure(), "", []

            events = await storage.get_session_events(session.session_id)
            spans = await storage.get_session_spans(session.session_id)

            _current_session_id[0] = session.session_id
            _current_events[0] = events
            _current_spans[0] = spans
            _current_session[0] = session

            timeline = build_timeline_figure(spans, events)
            event_stream = build_event_timeline(events)
            tree_data = format_trace_tree(spans)
            tree_json = json.dumps(tree_data, indent=2)

            events_table = format_events_table(events)

            stats = get_stats_summary(events)
            summary_md = (
                f"**Session**: `{session.session_id[:16]}...`  |  "
                f"**Agent**: `{session.metadata.agent_id}`  |  "
                f"**Status**: {session.status.value}  |  "
                f"**Events**: {stats['total_events']}  |  "
                f"**Errors**: {stats['error_count']}  |  "
                f"**Tool Calls**: {stats['tool_call_count']}"
            )

            return summary_md, events, spans, spans, timeline, event_stream, tree_json, events_table

        return asyncio.get_event_loop().run_until_complete(load())

    # ---- Page: Trace Viewer ----

    async def refresh_trace_fn() -> tuple:
        if not _current_session_id[0]:
            return go.Figure(), go.Figure(), "", [], ""

        session = await storage.get_session(_current_session_id[0])
        if not session:
            return go.Figure(), go.Figure(), "", [], ""

        events = await storage.get_session_events(session.session_id)
        spans = await storage.get_session_spans(session.session_id)
        _current_events[0] = events
        _current_spans[0] = spans

        timeline = build_timeline_figure(spans, events)
        event_stream = build_event_timeline(events)
        tree_data = format_trace_tree(spans)
        tree_json = json.dumps(tree_data, indent=2)
        events_table = format_events_table(events)

        return timeline, event_stream, tree_json, tree_data, events_table

    # ---- Page: Replay ----

    async def load_replay_fn(session_id: str) -> tuple:
        if not session_id:
            return "## No session selected", {}, go.Figure(), "", gr.update(maximum=0, value=0)

        loaded = await engine.load_session(session_id)
        if not loaded:
            return "## Session not found", {}, go.Figure(), "", gr.update(maximum=0, value=0)

        state = engine.get_state_summary()
        slider_max = max(0, state["total_events"] - 1)
        markdown = format_replay_state(state)

        spans = await storage.get_session_spans(session_id)
        events = await storage.get_session_events(session_id)
        timeline = build_timeline_figure(spans, events)

        return markdown, state, timeline, get_replay_markdown(None, -1, state["total_events"]), gr.update(maximum=slider_max, value=0)

    async def replay_step_fn(direction: str, steps: int = 1) -> tuple:
        if not engine.is_loaded:
            return "## No session loaded", {}, go.Figure(), "", 0

        if direction == "forward":
            await engine.step_forward(steps)
        elif direction == "backward":
            await engine.step_backward(steps)

        state = engine.get_state_summary()
        event = engine.state.get_current_event()

        spans = await storage.get_session_spans(engine.state.session.session_id)
        events = engine.state.visible_events
        highlight_id = event.span_id if event else None
        timeline = build_timeline_figure(spans, events, highlight_span_id=highlight_id)

        event_detail = get_replay_markdown(event, state["current_index"], state["total_events"])
        return format_replay_state(state), state, timeline, event_detail, state["current_index"]

    async def replay_seek_fn(position: float) -> tuple:
        if not engine.is_loaded:
            return "## No session loaded", {}, go.Figure(), "", 0

        idx = int(position)
        await engine.seek(idx)

        state = engine.get_state_summary()
        event = engine.state.get_current_event()

        spans = await storage.get_session_spans(engine.state.session.session_id)
        events = engine.state.visible_events
        highlight_id = event.span_id if event else None
        timeline = build_timeline_figure(spans, events, highlight_span_id=highlight_id)

        event_detail = get_replay_markdown(event, state["current_index"], state["total_events"])
        return format_replay_state(state), state, timeline, event_detail, idx

    # ---- Page: Analysis ----

    async def run_analysis_fn() -> tuple:
        if not _current_session_id[0] or not _current_session[0]:
            return "## No session selected for analysis", go.Figure(), go.Figure(), "", "", ""

        session = _current_session[0]
        events = _current_events[0]
        spans = _current_spans[0]

        score = scorer.compute(session, events, spans)

        diagnoses = await diagnostics.analyze(session, events, spans)
        suggestions_list = await suggestions.generate(session, events, spans, diagnoses)

        gauge = build_reliability_gauge(score)
        error_chart = build_error_chart(events)
        duration_chart = build_span_duration_chart(spans)

        label = ReliabilityScorer.get_score_label(score)
        summary = (
            f"**Reliability Score**: {score}/100 ({label})\n\n"
            f"**Error Count**: {diagnoses.get('error_count', 0)}\n"
            f"**Tool Failure Rate**: {diagnoses.get('tool_failure_rate', 0)*100:.1f}%\n"
            f"**Avg Decision Confidence**: {diagnoses.get('avg_decision_confidence', 'N/A')}\n"
            f"**Error Clusters**: {len(diagnoses.get('error_clusters', []))}"
        )

        rca_text = diagnoses.get("llm_rca", "")
        sug_text = ""
        for s in suggestions_list:
            sug_text += f"### {s['title']}\n**Issue**: {s['issue']}\n**Fix**: {s['fix']}\n**Impact**: {s['impact']}\n**Priority**: {s['priority']}\n\n---\n\n"

        anomalies = ReliabilityScorer.get_anomalies(events, spans, cfg.analysis.anomaly_threshold)
        anomalies_text = "\n\n".join(
            f"- **{a['type']}**: {a.get('name', a.get('error_type', ''))} (z-score: {a.get('z_score', '')})"
            for a in anomalies
        ) if anomalies else "No anomalies detected"

        return summary, gauge, error_chart, duration_chart, rca_text, sug_text

    # ---- Build the UI ----
    with gr.Blocks(
        theme=gr.themes.Soft(),
        title="FlowLens - Agent Observability Dashboard",
        css="""
        .container { max-width: 100% !important; }
        .status-badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.85em; }
        .session-row { cursor: pointer; }
        footer { display: none !important; }
        """
    ) as app:
        gr.Markdown(
            "# 🔭 FlowLens — Agent Observability & Debugging Dashboard",
            elem_id="header"
        )

        with gr.Tabs():
            # ---- Tab 1: Sessions ----
            with gr.TabItem("📋 Sessions"):
                with gr.Row():
                    status_filter = gr.Dropdown(
                        choices=["all", "completed", "failed", "running", "crashed"],
                        value="all",
                        label="Status Filter",
                        scale=1,
                    )
                    tag_filter = gr.Textbox(
                        label="Tags (comma-separated)",
                        placeholder="e.g. demo, production",
                        scale=1,
                    )
                    search_input = gr.Textbox(
                        label="Search",
                        placeholder="Search session ID, agent ID...",
                        scale=1,
                    )
                    limit_input = gr.Number(value=20, label="Limit", minimum=1, maximum=200, scale=1)
                    refresh_btn = gr.Button("🔄 Refresh", scale=1, variant="primary")

                session_info = gr.Markdown("Click a session ID to view details")
                session_table = gr.Dataframe(
                    headers=["ID", "Agent", "Type", "Status", "Events", "Errors",
                            "Duration", "Reliability", "Tags"],
                    label="Sessions",
                    interactive=False,
                    wrap=True,
                )

                def on_table_select(evt: gr.EventData, table_data: list[list]):
                    if evt._data and len(evt._data) > 1:
                        row_idx = evt._data[1]
                        if row_idx is not None and 0 <= row_idx < len(table_data):
                            session_id_short = table_data[row_idx][0]
                            return session_id_short
                    return ""

                session_id_input = gr.Textbox(label="Selected Session ID", visible=False)

                session_table.select(
                    fn=on_table_select,
                    inputs=[session_table],
                    outputs=[session_id_input],
                )

                refresh_btn.click(
                    fn=list_sessions_fn,
                    inputs=[status_filter, limit_input, tag_filter, search_input],
                    outputs=[session_table, session_info, gr.Textbox(visible=False)],
                )

                status_filter.change(
                    fn=list_sessions_fn,
                    inputs=[status_filter, limit_input, tag_filter, search_input],
                    outputs=[session_table, session_info, gr.Textbox(visible=False)],
                )

                limit_input.change(
                    fn=list_sessions_fn,
                    inputs=[status_filter, limit_input, tag_filter, search_input],
                    outputs=[session_table, session_info, gr.Textbox(visible=False)],
                )

                tag_filter.submit(
                    fn=list_sessions_fn,
                    inputs=[status_filter, limit_input, tag_filter, search_input],
                    outputs=[session_table, session_info, gr.Textbox(visible=False)],
                )

                search_input.submit(
                    fn=list_sessions_fn,
                    inputs=[status_filter, limit_input, tag_filter, search_input],
                    outputs=[session_table, session_info, gr.Textbox(visible=False)],
                )

                # Load selected session
                load_session_btn = gr.Button("📂 View Selected Session", variant="primary")

            # ---- Tab 2: Trace Viewer ----
            with gr.TabItem("🔍 Trace Viewer"):
                trace_summary = gr.Markdown("Select a session and click 'View Selected Session' to load traces")
                with gr.Row():
                    with gr.Column(scale=2):
                        timeline_plot = gr.Plot(label="Timeline")
                    with gr.Column(scale=1):
                        event_stream_plot = gr.Plot(label="Event Stream")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Span Tree")
                        span_tree = gr.JSON(label="Span Tree")
                    with gr.Column(scale=2):
                        gr.Markdown("### Events Table")
                        events_table = gr.Dataframe(
                            headers=["#", "Type", "Time", "Span", "Summary"],
                            label="Events",
                            interactive=False,
                            wrap=True,
                            column_widths=["3%", "10%", "12%", "10%", "65%"],
                        )

                refresh_trace_btn = gr.Button("🔄 Refresh Trace")

                load_session_btn.click(
                    fn=view_session,
                    inputs=[session_id_input],
                    outputs=[trace_summary, gr.State(), gr.State(), gr.State(),
                            timeline_plot, event_stream_plot, span_tree, events_table],
                )

                refresh_trace_btn.click(
                    fn=refresh_trace_fn,
                    outputs=[timeline_plot, event_stream_plot, span_tree, gr.State(), events_table],
                )

            # ---- Tab 3: Replay ----
            with gr.TabItem("▶️ Replay"):
                with gr.Row():
                    replay_session_input = gr.Textbox(label="Session ID", scale=3)
                    load_replay_btn = gr.Button("📂 Load Session", scale=1, variant="primary")

                replay_state_md = gr.Markdown("## No session loaded")
                replay_state_json = gr.JSON(label="State", visible=False)

                replay_timeline = gr.Plot(label="Timeline")

                with gr.Row():
                    replay_slider = gr.Slider(minimum=0, maximum=100, value=0, step=1,
                                               label="Event Position", scale=4)

                with gr.Row():
                    step_back_btn = gr.Button("⏪ Step Back (10)", scale=1)
                    step_back_1_btn = gr.Button("◀️ Step Back", scale=1)
                    step_fwd_1_btn = gr.Button("▶️ Step Forward", scale=1)
                    step_fwd_btn = gr.Button("⏩ Step Forward (10)", scale=1)
                    reset_btn = gr.Button("🔄 Reset", scale=1)

                replay_event_detail = gr.Markdown("## Event Detail")

                load_replay_btn.click(
                    fn=load_replay_fn,
                    inputs=[replay_session_input],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

                step_fwd_1_btn.click(
                    fn=replay_step_fn,
                    inputs=[gr.State("forward"), gr.State(1)],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

                step_fwd_btn.click(
                    fn=replay_step_fn,
                    inputs=[gr.State("forward"), gr.State(10)],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

                step_back_1_btn.click(
                    fn=replay_step_fn,
                    inputs=[gr.State("backward"), gr.State(1)],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

                step_back_btn.click(
                    fn=replay_step_fn,
                    inputs=[gr.State("backward"), gr.State(10)],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

                reset_btn.click(
                    fn=load_replay_fn,
                    inputs=[replay_session_input],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

                replay_slider.change(
                    fn=replay_seek_fn,
                    inputs=[replay_slider],
                    outputs=[replay_state_md, replay_state_json, replay_timeline,
                            replay_event_detail, replay_slider],
                )

            # ---- Tab 4: Analysis ----
            with gr.TabItem("📊 Analysis"):
                analysis_summary = gr.Markdown("Load a session in the Trace Viewer tab first, then click Analyze")
                with gr.Row():
                    with gr.Column(scale=1):
                        reliability_gauge = gr.Plot(label="Reliability Score")
                    with gr.Column(scale=1):
                        error_chart_plot = gr.Plot(label="Error Distribution")
                    with gr.Column(scale=1):
                        duration_chart_plot = gr.Plot(label="Span Durations")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Anomaly Detection")
                        anomalies_text = gr.Markdown("No anomalies detected")
                    with gr.Column(scale=2):
                        gr.Markdown("### Root Cause Analysis")
                        rca_output = gr.Markdown("Run analysis to see root cause analysis")

                with gr.Row():
                    gr.Markdown("### Improvement Suggestions")
                    suggestions_output = gr.Markdown("Run analysis to see suggestions")

                analyze_btn = gr.Button("🔍 Run Analysis", variant="primary", size="lg")

                analyze_btn.click(
                    fn=run_analysis_fn,
                    outputs=[analysis_summary, reliability_gauge, error_chart_plot,
                            duration_chart_plot, rca_output, suggestions_output],
                )

            # ---- Tab 5: About ----
            with gr.TabItem("ℹ️ About"):
                gr.Markdown(f"""
                ## FlowLens v0.1.0

                **Open-source observability and debugging platform for agentic AI workflows.**

                ### Quick Start
                ```python
                from flowlens.recorder import SessionRecorder

                with SessionRecorder("my_agent") as sr:
                    sr.record_reasoning("Starting analysis...")
                    sr.record_tool_call("search", {{"q": "answers"}})
                    sr.record_tool_result("tc_1", "results here")
                    sr.record_decision(["opt_a", "opt_b"], selected="opt_a")
                ```

                ### Features
                - **Session Recording** — Capture complete agent traces
                - **Replay Engine** — Step through past runs with full context
                - **Timeline Visualization** — See spans, events, and errors at a glance
                - **Reliability Scoring** — Automated quality metrics (0-100)
                - **Root-Cause Analysis** — LLM-powered diagnostics
                - **Multi-Agent Support** — Trace handoffs and coordination

                ### Configuration
                Set environment variables:
                - `FLOWLENS_LLM_PROVIDER` — `deepseek`, `gemini`, `groq`, or `none`
                - `FLOWLENS_LLM_API_KEY` — Your API key for the LLM provider
                - `FLOWLENS_SQLITE_PATH` — Path to SQLite database
                """)

        # ---- Footer ----
        gr.Markdown("---\n*FlowLens v0.1.0 — Open-source agent observability*")

    # Load initial data
    initial_sessions = asyncio.get_event_loop().run_until_complete(
        storage.list_sessions(limit=20)
    )
    session_table.value = [
        [s.session_id[:12], s.agent_id, s.agent_type, s.status.value,
         s.event_count, s.error_count,
         f"{s.duration_ms:.0f}ms" if s.duration_ms else "-",
         f"{s.reliability_score}/100" if s.reliability_score else "-",
         ", ".join(s.tags[:3]) if s.tags else "-"]
        for s in initial_sessions
    ]
    session_info.value = f"Loaded {len(initial_sessions)} sessions"

    return app


def launch(config: Optional[FlowLensConfig] = None) -> None:
    app = build_app(config)
    cfg = config or FlowLensConfig()
    app.launch(
        server_name=cfg.dashboard.host,
        server_port=cfg.dashboard.port,
        share=cfg.dashboard.share,
    )
