from __future__ import annotations

from typing import Any, Optional

import plotly.graph_objects as go
import plotly.express as px

from flowlens.schema import Span, SpanEvent
from flowlens.schema.events import EventType

TIMELINE_COLORS = {
    "root": "#636EFA",
    "action": "#00CC96",
    "tool": "#FFA15A",
    "llm": "#AB63FA",
    "reasoning": "#FFC107",
    "handoff": "#E45756",
    "memory": "#54A24B",
    "user_input": "#F58518",
    "agent_output": "#72B7B2",
    "error": "#EF553B",
    "default": "#B6E880",
}

EVENT_COLORS = {
    EventType.REASONING: "#FFC107",
    EventType.TOOL_CALL: "#FFA15A",
    EventType.TOOL_RESULT: "#00CC96",
    EventType.DECISION: "#AB63FA",
    EventType.ERROR: "#EF553B",
    EventType.LLM_CALL: "#636EFA",
    EventType.LLM_RESULT: "#72B7B2",
    EventType.USER_INPUT: "#F58518",
    EventType.AGENT_OUTPUT: "#00CC96",
    EventType.HANDOFF: "#E45756",
    EventType.MEMORY_READ: "#54A24B",
    EventType.MEMORY_WRITE: "#2CA02C",
    EventType.CHECKPOINT: "#D62728",
}


def build_timeline_figure(
    spans: list[Span],
    events: list[SpanEvent],
    highlight_span_id: Optional[str] = None,
    height: int = 400,
) -> go.Figure:
    fig = go.Figure()

    if not spans:
        fig.add_annotation(text="No spans recorded", showarrow=False)
        fig.update_layout(height=height)
        return fig

    visible_spans = [s for s in spans if s.end_time is not None]
    if not visible_spans:
        visible_spans = spans[:1]

    for i, span in enumerate(visible_spans):
        color = TIMELINE_COLORS.get(span.span_type, TIMELINE_COLORS["default"])
        if span.span_id == highlight_span_id:
            color = "#FF0000"
            line_width = 3
        else:
            line_width = 2

        y_pos = len(visible_spans) - i - 1
        start = span.start_time.isoformat()
        end = span.end_time.isoformat() if span.end_time else start

        hover_text = (
            f"<b>{span.name}</b><br>"
            f"Type: {span.span_type}<br>"
            f"Status: {span.status.value}<br>"
            f"Duration: {span.duration_ms:.0f}ms" if span.duration_ms else f"<b>{span.name}</b><br>Type: {span.span_type}<br>Status: {span.status.value}"
        )

        fig.add_trace(go.Scatter(
            x=[start, end],
            y=[y_pos, y_pos],
            mode="lines+markers",
            line=dict(color=color, width=line_width),
            marker=dict(size=8, color=color, symbol="circle"),
            name=span.name,
            text=hover_text,
            hoverinfo="text",
            showlegend=False,
        ))

    error_events = [e for e in events if e.event_type == EventType.ERROR]
    if error_events:
        for err in error_events:
            fig.add_trace(go.Scatter(
                x=[err.timestamp.isoformat()],
                y=[len(visible_spans) / 2],
                mode="markers",
                marker=dict(size=12, color="#EF553B", symbol="x"),
                name="Error",
                text=f"<b>Error:</b> {err.data.get('error_type', '')}<br>{err.data.get('message', '')[:100]}",
                hoverinfo="text",
                showlegend=False,
            ))

    fig.update_layout(
        height=height,
        title="Session Timeline",
        xaxis_title="Time",
        yaxis=dict(
            showticklabels=False,
            title="Spans",
        ),
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="closest",
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="#f8f9fa",
    )

    return fig


def build_event_timeline(
    events: list[SpanEvent],
    max_events: int = 100,
    height: int = 300,
) -> go.Figure:
    fig = go.Figure()

    display_events = events[-max_events:] if len(events) > max_events else events
    if not display_events:
        fig.add_annotation(text="No events", showarrow=False)
        fig.update_layout(height=height)
        return fig

    x_vals = list(range(len(display_events)))
    colors = []
    hover_texts = []
    sizes = []

    for i, e in enumerate(display_events):
        color = EVENT_COLORS.get(e.event_type, "#B6E880")
        colors.append(color)
        sizes.append(8)

        if e.event_type == EventType.REASONING:
            text = f"[{i}] Reasoning: {e.data.get('content', '')[:80]}..."
        elif e.event_type == EventType.TOOL_CALL:
            text = f"[{i}] Tool: {e.data.get('tool_name', '')}(...)"
        elif e.event_type == EventType.ERROR:
            text = f"[{i}] Error: {e.data.get('error_type', '')}: {e.data.get('message', '')[:80]}"
            sizes[-1] = 12
        elif e.event_type == EventType.DECISION:
            text = f"[{i}] Decision: {e.data.get('selected', '')}"
        elif e.event_type == EventType.LLM_CALL:
            text = f"[{i}] LLM: {e.data.get('model', '')}"
        elif e.event_type == EventType.HANDOFF:
            text = f"[{i}] Handoff: {e.data.get('from_agent', '')} -> {e.data.get('to_agent', '')}"
        else:
            text = f"[{i}] {e.event_type.value}"
        hover_texts.append(text)

    fig.add_trace(go.Scatter(
        x=x_vals,
        y=[1] * len(x_vals),
        mode="markers",
        marker=dict(
            color=colors,
            size=sizes,
            symbol="circle",
            line=dict(color="white", width=1),
        ),
        text=hover_texts,
        hoverinfo="text",
        showlegend=False,
    ))

    legend_items = []
    seen = set()
    for e in display_events:
        if e.event_type.value not in seen:
            seen.add(e.event_type.value)
            legend_items.append(
                go.Scatter(
                    x=[None], y=[None],
                    mode="markers",
                    marker=dict(size=8, color=EVENT_COLORS.get(e.event_type, "#B6E880")),
                    name=e.event_type.value,
                )
            )

    fig.update_layout(
        height=height,
        title="Event Stream",
        xaxis_title="Event Index",
        yaxis=dict(showticklabels=False, range=[0.5, 1.5]),
        margin=dict(l=20, r=20, t=40, b=20),
        hovermode="closest",
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="#f8f9fa",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.3,
            xanchor="center",
            x=0.5,
            font=dict(size=10),
        ),
    )

    return fig


def build_reliability_gauge(score: float, height: int = 250) -> go.Figure:
    if score < 0:
        score = 0
    if score > 100:
        score = 100

    color = "#22c55e" if score >= 70 else "#eab308" if score >= 50 else "#ef4444"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        number={"suffix": "/100", "font": {"size": 30, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "darkgray"},
            "bar": {"color": color, "thickness": 0.3},
            "steps": [
                {"range": [0, 30], "color": "#fecaca"},
                {"range": [30, 50], "color": "#fed7aa"},
                {"range": [50, 70], "color": "#fef08a"},
                {"range": [70, 90], "color": "#bbf7d0"},
                {"range": [90, 100], "color": "#86efac"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.5,
                "value": score,
            },
        },
    ))

    fig.update_layout(
        height=height,
        margin=dict(l=30, r=30, t=40, b=30),
        paper_bgcolor="#f8f9fa",
    )

    return fig


def build_error_chart(events: list[SpanEvent], height: int = 200) -> go.Figure:
    errors = [e for e in events if e.event_type == EventType.ERROR]
    if not errors:
        fig = go.Figure()
        fig.add_annotation(text="No errors", showarrow=False)
        fig.update_layout(height=height)
        return fig

    error_types: dict[str, int] = {}
    for e in errors:
        etype = e.data.get("error_type", "unknown")
        error_types[etype] = error_types.get(etype, 0) + 1

    fig = go.Figure(data=[
        go.Bar(
            x=list(error_types.keys()),
            y=list(error_types.values()),
            marker_color="#ef4444",
            text=list(error_types.values()),
            textposition="auto",
        )
    ])

    fig.update_layout(
        height=height,
        title="Error Distribution",
        xaxis_title="Error Type",
        yaxis_title="Count",
        margin=dict(l=20, r=20, t=40, b=20),
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="#f8f9fa",
    )

    return fig


def build_span_duration_chart(spans: list[Span], height: int = 200) -> go.Figure:
    with_duration = [s for s in spans if s.duration_ms is not None and s.duration_ms > 0]
    if not with_duration:
        fig = go.Figure()
        fig.add_annotation(text="No duration data", showarrow=False)
        fig.update_layout(height=height)
        return fig

    names = [s.name[:30] for s in with_duration[-20:]]
    durations = [s.duration_ms for s in with_duration[-20:]]
    colors = [TIMELINE_COLORS.get(s.span_type, TIMELINE_COLORS["default"]) for s in with_duration[-20:]]

    fig = go.Figure(data=[
        go.Bar(
            y=list(reversed(names)),
            x=list(reversed(durations)),
            orientation="h",
            marker_color=list(reversed(colors)),
            text=[f"{d:.0f}ms" for d in reversed(durations)],
            textposition="outside",
        )
    ])

    fig.update_layout(
        height=height,
        title="Span Durations (last 20)",
        xaxis_title="Duration (ms)",
        margin=dict(l=20, r=60, t=40, b=20),
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="#f8f9fa",
    )

    return fig
