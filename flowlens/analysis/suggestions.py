from __future__ import annotations

from typing import Any, Optional

from flowlens.analysis.diagnostics import DiagnosticsEngine
from flowlens.analysis.reliability import ReliabilityScorer
from flowlens.llm.base import ProviderChain

SUGGESTION_PROMPT = """Based on the following agent execution analysis, suggest 3-5 concrete improvements to make the agent more reliable.

Session: {session_summary}
Reliability Score: {score}/100 ({score_label})
Tool Failure Rate: {tool_failure_rate}%
Error Count: {error_count}
Avg Decision Confidence: {avg_confidence}

Error Clusters:
{error_clusters}

Anomalies:
{anomalies}

For each suggestion, provide:
1. A short title
2. The specific issue (cite exact events if possible)
3. A concrete fix or improvement
4. Expected impact (e.g., "Would reduce error rate by ~40%")
5. Priority (high/medium/low)"""


class SuggestionEngine:
    def __init__(
        self,
        scorer: Optional[ReliabilityScorer] = None,
        diagnostics: Optional[DiagnosticsEngine] = None,
        llm_chain: Optional[ProviderChain] = None,
    ) -> None:
        self.scorer = scorer or ReliabilityScorer()
        self.diagnostics = diagnostics or DiagnosticsEngine(llm_chain=llm_chain)
        self.llm_chain = llm_chain

    async def generate(
        self,
        session: Any,
        events: list[Any],
        spans: list[Any],
        analysis_result: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        suggestions: list[dict[str, Any]] = []

        if analysis_result is None:
            analysis_result = await self.diagnostics.analyze(session, events, spans)

        score = session.reliability_score or 50.0

        rules = self._rule_based_suggestions(analysis_result, score)
        suggestions.extend(rules)

        if self.llm_chain and score < 80.0:
            llm_suggestions = await self._llm_suggestions(
                session, events, spans, analysis_result, score,
            )
            if llm_suggestions:
                suggestions.append(llm_suggestions)

        return suggestions

    def _rule_based_suggestions(
        self,
        analysis: dict[str, Any],
        score: float,
    ) -> list[dict[str, Any]]:
        rules: list[dict[str, Any]] = []

        error_count = analysis.get("error_count", 0)
        tool_failure = analysis.get("tool_failure_rate", 0.0)
        error_clusters = analysis.get("error_clusters", [])
        events = analysis.get("event_patterns", [])
        event_map = {p["type"]: p["count"] for p in events}

        if error_count > 5:
            rules.append({
                "title": "High Error Rate Detected",
                "issue": f"{error_count} errors occurred during execution ({tool_failure*100:.0f}% tool failure rate)",
                "fix": "Add structured error handling: try/except around tool calls, input validation before execution",
                "impact": f"Could eliminate ~{min(error_count, 10) * 10}% of errors with proper error boundaries",
                "priority": "high",
            })

        if tool_failure > 0.3:
            rules.append({
                "title": "Excessive Tool Retries",
                "issue": f"Tool calls fail {tool_failure*100:.0f}% of the time, wasting tokens and time",
                "fix": "Add pre-flight checks before tool calls, validate arguments, and implement exponential backoff",
                "impact": "Would reduce wasted tool calls by 50-80%",
                "priority": "high",
            })

        for cluster in error_clusters:
            if cluster["count"] >= 2:
                rules.append({
                    "title": f"Repeated Error: {cluster['error_type']}",
                    "issue": f"'{cluster['error_type']}' occurred {cluster['count']} times",
                    "fix": f"Add specific handling for {cluster['error_type']}: validate inputs, add retry logic, or provide clearer error messages to the agent",
                    "impact": f"Would eliminate {cluster['count']} repeated failures",
                    "priority": "medium",
                })

        reasoning_count = event_map.get("reasoning", 0)
        tool_count = event_map.get("tool_call", 0)
        if reasoning_count > 0 and tool_count > 0 and reasoning_count > tool_count * 3:
            rules.append({
                "title": "Excessive Reasoning Without Action",
                "issue": f"Agent is thinking ({reasoning_count} reasoning steps) much more than acting ({tool_count} tool calls)",
                "fix": "Reduce chain-of-thought verbosity, encourage faster decision-making with action thresholds",
                "impact": "Could reduce session time by 30-50%",
                "priority": "medium",
            })

        handoff_count = event_map.get("handoff", 0)
        if handoff_count > 3:
            rules.append({
                "title": "Frequent Agent Handoffs",
                "issue": f"{handoff_count} handoffs suggest fragmented multi-agent coordination",
                "fix": "Consolidate related tasks into fewer handoffs, improve context passing between agents",
                "impact": "Would reduce coordination overhead and context loss",
                "priority": "low",
            })

        if score < 50:
            rules.append({
                "title": "Critical Reliability Score",
                "issue": f"Overall reliability score is {score}/100 - agent is not performing reliably",
                "fix": "Review the error clusters and tool failures above. Add comprehensive error recovery, input validation, and structured planning",
                "impact": "Improving these areas could raise score to 70+",
                "priority": "high",
            })

        return rules

    async def _llm_suggestions(
        self,
        session: Any,
        events: list[Any],
        spans: list[Any],
        analysis: dict[str, Any],
        score: float,
    ) -> Optional[dict[str, Any]]:
        if not self.llm_chain:
            return None

        error_clusters_str = "\n".join(
            f"  {c['error_type']}: {c['count']} times" for c in analysis.get("error_clusters", [])
        ) or "  None"

        anomalies = analysis.get("anomalies", [])
        anomalies_str = "\n".join(
            f"  {a['type']}: {a.get('name', a.get('error_type', ''))}"
            for a in anomalies[:5]
        ) or "  None"

        session_summary = f"Agent: {session.metadata.agent_id}, Type: {session.metadata.agent_type}, Status: {session.status.value}"

        prompt = SUGGESTION_PROMPT.format(
            session_summary=session_summary,
            score=score,
            score_label=ReliabilityScorer.get_score_label(score),
            tool_failure_rate=round(analysis.get("tool_failure_rate", 0.0) * 100, 1),
            error_count=analysis.get("error_count", 0),
            avg_confidence=round(analysis.get("avg_decision_confidence", 0), 2) if analysis.get("avg_decision_confidence") else "N/A",
            error_clusters=error_clusters_str,
            anomalies=anomalies_str,
        )

        result = await self.llm_chain.generate(
            prompt=prompt,
            system_prompt="You are an expert AI agent debugging and optimization assistant. Provide concise, actionable suggestions.",
        )

        if result:
            return {
                "title": "LLM-Powered Analysis",
                "issue": "Pattern analysis from LLM review of the full trace",
                "fix": result,
                "impact": "AI-generated suggestions based on semantic analysis of agent behavior",
                "priority": "medium",
                "llm_generated": True,
            }
        return None
