# 🔭 FlowLens

**Open-source observability and debugging platform for agentic AI workflows.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)

FlowLens makes black-box agent runs transparent. Record complete agent sessions —
reasoning traces, tool calls, state transitions, decisions, and memory usage —
then replay, visualize, and diagnose them with powerful interactive tools.

---

## Why FlowLens?

**Agent debugging is hard.** When your multi-step agent run fails, you're left
digging through raw logs, guessing at state, and manually reconstructing what
happened. FlowLens gives you:

- **Session recording** — Capture everything your agent does with a simple context manager
- **Timeline visualization** — See spans, events, and errors at a glance
- **Replay engine** — Step through past runs with full state restoration
- **Reliability scoring** — Automated quality metrics from 0–100
- **Root-cause analysis** — Statistical + LLM-powered diagnostics
- **Multi-agent support** — Trace handoffs and coordination between agents

### For Claude Code & Claude Agent SDK Users

FlowLens is designed to complement frontier agent tools like Anthropic's
Claude Code and Claude Agent SDK. While these tools excel at agent execution,
FlowLens fills the observability gap:

| Capability | Claude | FlowLens |
|-----------|--------|----------|
| Agent execution | ✅ | — |
| Session recording | ❌ | ✅ Full traces |
| Timeline replay | ❌ | ✅ Step/back/seek |
| Error diagnosis | Basic logs | ✅ Tree + metrics + RCA |
| Multi-agent traces | ❌ | ✅ Handoff tracking |
| Reliability metrics | ❌ | ✅ Score + anomalies |
| Memory-aware tracing | ❌ | ✅ Memora integration |

> **FlowLens + Claude**: Run your Claude agent inside `SessionRecorder`, then
> open the dashboard to see exactly what happened — every tool call, every
> reasoning step, every state transition.

---

## Quick Start

### Install

```bash
pip install flowlens
```

### Record an agent session

```python
from flowlens.recorder import SessionRecorder

with SessionRecorder(agent_id="my_agent", agent_type="react") as sr:
    sr.record_reasoning("I need to search for information", phase="planning")

    tool_call_id = sr.record_tool_call("web_search", {"query": "AI news"})
    sr.record_tool_result(tool_call_id, {"results": ["..."]}, success=True)

    sr.record_decision(
        options=[{"action": "summarize"}, {"action": "search_more"}],
        selected="summarize",
        confidence=0.85,
    )

    sr.record_agent_output("Here's what I found...", output_type="text")
```

### Launch the dashboard

```bash
flowlens dashboard
```

Open http://127.0.0.1:7860 to explore your sessions.

---

## Features

### 📋 Session Recording

Record every event in your agent's execution: reasoning, tool calls, decisions,
errors, memory operations, LLM calls, and multi-agent handoffs. The recorder
works as a context manager that automatically handles session lifecycle.

```python
# Auto-instrument any agent loop
with SessionRecorder(agent_id="agent", agent_type="react") as sr:
    # Your agent logic here — add sr.record_* calls
    pass  # Session auto-finalizes on exit
```

### 🔍 Trace Viewer

Explore sessions through multiple lenses:
- **Timeline** — Time-ordered view of spans and events with error highlights
- **Span Tree** — Hierarchical view of agent actions (parent/child relationships)
- **Event Table** — Chronological list with expandable details for each event

### ▶️ Replay Engine

Step through past agent runs as if they're happening live:
- **Step Forward / Backward** — One event at a time or in batches
- **Seek** — Jump to any position with full state restoration
- **Event Detail** — See the exact reasoning, tool args, and results at each step

### 📊 Reliability Analysis

Automatically score your agent's performance:

```
Score = 100 - error_penalty - retry_penalty - latency_penalty - decision_penalty
```

- **Error clusters** — Group related failures for pattern detection
- **Anomaly detection** — Z-score analysis on durations and error rates
- **Improvement suggestions** — Actionable fixes for common failure modes

When configured with a free-tier LLM (DeepSeek, Gemini, or Groq), FlowLens
generates natural-language root-cause analysis:

> *"Agent misdiagnosed CSV parsing error. Instead of inspecting the malformed
> row, it skipped all bad data silently. Suggested fix: inspect and report
> malformed rows instead of skipping."*

### 🤝 Multi-Agent Support

Trace complex multi-agent workflows with handoff tracking:

```python
sr.record_handoff(
    from_agent="researcher",
    to_agent="coder",
    context={"task": "implement", "spec": {...}},
    reason="Research complete",
)
```

The dashboard shows cross-agent handoffs in the timeline and span tree.

### 🧠 Memora Integration

FlowLens optionally integrates with [Memora](https://github.com/your-org/memora)
for memory-aware tracing:

```python
from flowlens.integrations.memora import MemoraTracer

tracer = MemoraTracer()
tracer.instrument(session_recorder)
# Now all MemoraAgent.observe(), remember(), and store_fact() calls
# are automatically traced with memory-specific events.
```

### 🤖 Claude SDK Integration

Auto-instrument Anthropic's Claude client to automatically record LLM calls and
tool usage:

```python
import anthropic
from flowlens.integrations.claude import ClaudeIntegration
from flowlens.recorder import SessionRecorder

with SessionRecorder(agent_id="claude-agent", agent_type="claude") as sr:
    integration = ClaudeIntegration()
    integration.instrument(sr)

    client = anthropic.Anthropic()
    integration.wrap_client(client)  # Auto-records calls

    # Every messages.create() is traced: LLM calls, tool use, responses
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": "Research AI observability tools"}],
    )
    # Tool results can be recorded manually:
    for block in response.content:
        if block.type == "tool_use":
            integration.record_tool_result(block.id, "results here")
```

Requires `pip install flowlens[claude]` or `pip install anthropic`.

---

## CLI Usage

```bash
# Launch the interactive dashboard
flowlens dashboard

# Launch the FastAPI server
flowlens api

# List recorded sessions
flowlens list
flowlens list failed   # Filter by status

# Analyze a specific session
flowlens analyze <session_id>

# Export a session to JSON
flowlens export <session_id>
```

---

## Configuration

FlowLens is configured via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `FLOWLENS_SQLITE_PATH` | `~/.flowlens/sessions.db` | Database location |
| `FLOWLENS_DASHBOARD_HOST` | `127.0.0.1` | Dashboard bind address |
| `FLOWLENS_DASHBOARD_PORT` | `7860` | Dashboard port |
| `FLOWLENS_DASHBOARD_SHARE` | `false` | Enable public sharing |
| `FLOWLENS_LLM_PROVIDER` | `none` | LLM for analysis (`deepseek`, `gemini`, `groq`, `auto`) |
| `FLOWLENS_LLM_API_KEY` | — | API key for the LLM provider |
| `FLOWLENS_API_PORT` | `8000` | REST API port |
| `FLOWLENS_AUTO_ANALYZE` | `false` | Auto-run analysis on recordings |

---

## Architecture

```
Agent Code → SessionRecorder → SQLite Storage → Replay Engine → Gradio Dashboard
                                                  ↓
                                           Analysis Engine
                                           (Stats + LLM)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for full details on the event schema,
span model, storage layout, and replay mechanics.

---

## Demo

```bash
# Seed the demo database with healthy and failing agent sessions
python demo/scenarios/debugging_failing_multiagent.py

# Launch the dashboard
flowlens dashboard
```

The demo creates two multi-agent (researcher ↔ coder) sessions:
- **Healthy** — Smooth execution with correct error handling
- **Failing** — 4 errors, wrong diagnosis, 3 wasted retries

Compare reliability scores, step through the failing session to find the exact
point where the researcher misread the error, and see the analysis engine
generate fix suggestions.

---

## Project Status

**v0.1.0 — Alpha.** Core functionality is in place:
- ✅ Session recording with 16 event types
- ✅ SQLite and filesystem storage backends
- ✅ Replay engine with forward/backward/seek
- ✅ Gradio dashboard with timeline, trace tree, and replay controls
- ✅ Reliability scoring and anomaly detection
- ✅ LLM-powered diagnostics (DeepSeek, Gemini, Groq)
- ✅ Multi-agent support with handoff tracking
- ✅ Memora integration for memory-aware tracing
- ✅ Claude SDK auto-instrumentation
- ✅ Session search, tag filtering, and event search
- ✅ CLI and FastAPI API
- ✅ Docker Compose setup
- ✅ Demo scenarios

---

## Development

```bash
git clone https://github.com/shubhmartin107-web/flowlens
cd flowlens

# Install with dev dependencies
make dev

# Run tests
make test

# Lint
make lint
```

---

## License

MIT — See [LICENSE](LICENSE) for details.
