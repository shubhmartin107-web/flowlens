from __future__ import annotations

from typing import Any


def build_metrics_html(
    total_events: int = 0,
    error_count: int = 0,
    tool_calls: int = 0,
    decisions: int = 0,
    handoffs: int = 0,
    duration_ms: float = 0.0,
    reliability: float = 0.0,
) -> str:
    lines = [
        "<div style='display: flex; flex-wrap: wrap; gap: 16px;'>",
        _metric_card("Total Events", str(total_events), "#636EFA"),
        _metric_card("Errors", str(error_count), "#EF553B" if error_count > 0 else "#22c55e"),
        _metric_card("Tool Calls", str(tool_calls), "#FFA15A"),
        _metric_card("Decisions", str(decisions), "#AB63FA"),
        _metric_card("Handoffs", str(handoffs), "#E45756"),
        _metric_card("Duration", f"{duration_ms:.0f}ms" if duration_ms else "-", "#00CC96"),
        _metric_card("Reliability", f"{reliability:.0f}/100" if reliability else "-",
                     "#22c55e" if reliability >= 70 else "#eab308" if reliability >= 50 else "#ef4444"),
        "</div>",
    ]
    return "\n".join(lines)


def _metric_card(label: str, value: str, color: str) -> str:
    return f"""
    <div style="
        background: white;
        border-radius: 8px;
        padding: 12px 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        border-left: 4px solid {color};
        min-width: 120px;
        flex: 1;
    ">
        <div style="font-size: 0.8em; color: #666; margin-bottom: 4px;">{label}</div>
        <div style="font-size: 1.5em; font-weight: bold; color: {color};">{value}</div>
    </div>
    """


def build_stats_table(data: dict[str, Any]) -> str:
    type_counts = data.get("type_counts", {})
    if not type_counts:
        return "No event data"
    total = sum(type_counts.values())
    lines = [
        "| Event Type | Count | % |",
        "|-----------|------|---|",
    ]
    for etype, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        pct = f"{count/total*100:.1f}" if total > 0 else "0"
        lines.append(f"| {etype} | {count} | {pct}% |")
    return "\n".join(lines)
