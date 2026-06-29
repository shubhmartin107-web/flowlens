from __future__ import annotations

import numpy as np
from typing import Any, Optional

from flowlens.schema import Session, Span, SpanEvent
from flowlens.schema.events import EventType, get_event_field


class ReliabilityScorer:
    MAX_SCORE = 100.0

    # Penalty weights
    ERROR_WEIGHT = 40.0
    RETRY_WEIGHT = 20.0
    LATENCY_WEIGHT = 20.0
    DECISION_WEIGHT = 20.0

    def __init__(self) -> None:
        self.scores: dict[str, float] = {}

    def compute(
        self,
        session: Session,
        events: list[SpanEvent],
        spans: list[Span],
    ) -> float:
        error_penalty = self._error_penalty(events)
        retry_penalty = self._retry_penalty(events)
        latency_penalty = self._latency_penalty(spans)
        decision_penalty = self._decision_penalty(events)

        score = self.MAX_SCORE - error_penalty - retry_penalty - latency_penalty - decision_penalty
        score = max(0.0, min(self.MAX_SCORE, score))

        session.reliability_score = round(score, 1)
        self.scores[session.session_id] = round(score, 1)
        return round(score, 1)

    def _error_penalty(self, events: list[SpanEvent]) -> float:
        errors = [e for e in events if e.event_type == EventType.ERROR]
        if not errors:
            return 0.0

        severity_weights = {
            "info": 0.2, "warning": 0.4, "error": 1.0, "critical": 2.0,
        }
        total = sum(severity_weights.get(get_event_field(e, "severity", "error"), 1.0) for e in errors)
        return min(self.ERROR_WEIGHT, total * 8.0)

    def _retry_penalty(self, events: list[SpanEvent]) -> float:
        tool_calls = [e for e in events if e.event_type == EventType.TOOL_CALL]
        tool_results = [e for e in events if e.event_type == EventType.TOOL_RESULT]
        failures = [r for r in tool_results if get_event_field(r, "success") is False]
        if not tool_calls:
            return 0.0
        failure_rate = len(failures) / len(tool_calls)
        return min(self.RETRY_WEIGHT, failure_rate * self.RETRY_WEIGHT * 1.5)

    def _latency_penalty(self, spans: list[Span]) -> float:
        durations = [
            s.duration_ms for s in spans
            if s.duration_ms is not None and s.duration_ms > 0
        ]
        if len(durations) < 3:
            return 0.0

        arr = np.array(durations)
        p95 = np.percentile(arr, 95)
        median = np.median(arr)
        if median == 0:
            return 0.0

        ratio = p95 / median if median > 0 else 1.0
        if ratio < 3.0:
            return 0.0
        return min(self.LATENCY_WEIGHT, (ratio - 3.0) * 4.0)

    def _decision_penalty(self, events: list[SpanEvent]) -> float:
        decisions = [e for e in events if e.event_type == EventType.DECISION]
        if not decisions:
            return 0.0

        low_conf = 0
        for d in decisions:
            conf = get_event_field(d, "confidence")
            if conf is not None and conf < 0.5:
                low_conf += 1

        if low_conf == 0:
            return 0.0
        return min(self.DECISION_WEIGHT, (low_conf / len(decisions)) * self.DECISION_WEIGHT * 2.0)

    @staticmethod
    def get_score_label(score: float) -> str:
        if score >= 90:
            return "Excellent"
        elif score >= 70:
            return "Good"
        elif score >= 50:
            return "Fair"
        elif score >= 30:
            return "Poor"
        else:
            return "Unreliable"

    @staticmethod
    def get_anomalies(
        events: list[SpanEvent],
        spans: list[Span],
        threshold: float = 2.0,
    ) -> list[dict[str, Any]]:
        anomalies: list[dict[str, Any]] = []

        durations = [
            s.duration_ms for s in spans
            if s.duration_ms is not None and s.duration_ms > 0
        ]
        if len(durations) >= 5:
            arr = np.array(durations)
            mean, std = np.mean(arr), np.std(arr)
            if std > 0:
                for span in spans:
                    if span.duration_ms and abs(span.duration_ms - mean) > threshold * std:
                        anomalies.append({
                            "type": "duration_anomaly",
                            "span_id": span.span_id,
                            "name": span.name,
                            "duration_ms": span.duration_ms,
                            "z_score": round(abs(span.duration_ms - mean) / std, 2),
                        })

        errors_by_type: dict[str, int] = {}
        for e in events:
            if e.event_type == EventType.ERROR:
                etype = get_event_field(e, "error_type", "unknown")
                errors_by_type[etype] = errors_by_type.get(etype, 0) + 1

        if errors_by_type:
            max_err = max(errors_by_type.values())
            for etype, count in errors_by_type.items():
                if count > 1:
                    anomalies.append({
                        "type": "error_cluster",
                        "error_type": etype,
                        "count": count,
                    })

        return anomalies
