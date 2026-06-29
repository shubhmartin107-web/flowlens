# FlowLens Architecture

## Overview

FlowLens is an open-source observability and debugging platform for agentic AI
workflows. It makes black-box agent runs transparent by providing full session
recording, replay, visualization, reliability metrics, and automated diagnostics.

## Core Abstractions

### Session

A `Session` represents one complete agent run. It is the top-level container:

- **session_id** — unique identifier
- **metadata** — agent_id, agent_type, tags, user_metadata
- **status** — running / completed / failed / crashed / cancelled
- **timestamps** — start_time, end_time, duration_ms
- **counters** — event_count, span_count, error_count, tool_call_count
- **reliability_score** — computed after analysis (0–100)

### Span

A `Span` represents a unit of work within a session. Spans form a tree
(parent/child), inspired by OpenTelemetry tracing:

- **span_id**, **parent_span_id**, **trace_id** — hierarchy
- **name**, **span_type** — what kind of work (action, tool, llm, reasoning, etc.)
- **status** — created / running / completed / failed / cancelled
- **timestamps** — start_time, end_time, duration_ms
- **input / output / error** — the work's payload

Span types: `action`, `tool`, `llm`, `reasoning`, `handoff`, `memory`,
`user_input`, `agent_output`, `root`

### SpanEvent

A `SpanEvent` is a point-in-time occurrence within a span. Events are granular
and typed for structured analysis:

| Event Type        | Captures                                       |
|-------------------|------------------------------------------------|
| session_start     | Session initialization                         |
| session_end       | Session completion / failure                   |
| span_start        | Span starts (name, type, input)                |
| span_end          | Span finishes (status, output, error)          |
| reasoning         | Agent thought / chain-of-thought               |
| tool_call         | Tool invocation (name, arguments)              |
| tool_result       | Tool response (result, success, duration)      |
| decision          | Agent decision (options, selected, confidence) |
| memory_read       | Memory retrieval                               |
| memory_write      | Memory storage (key, content, tier)            |
| error             | Error occurrence (type, message, severity)     |
| llm_call          | LLM request (model, provider, prompt)          |
| llm_result        | LLM response (completion, tokens, duration)    |
| user_input        | User message to agent                          |
| agent_output      | Agent message to user                          |
| handoff           | Multi-agent handoff (from, to, context)        |
| checkpoint        | State snapshot for replay                      |

## Data Flow

```
Agent Execution
      │
      ▼
SessionRecorder (context manager)
      │
      ├──► Span stack management
      ├──► Event emission
      ├──► Automatic checkpoints
      │
      ▼
Storage Layer (SQLite / FileSystem)
      │
      ├──► sessions table
      ├──► spans table
      ├──► events table
      │
      ▼
    ┌───┴───┐
    │       │
 Replay   Analysis
 Engine   Engine
    │       │
    └───┬───┘
        │
        ▼
   Dashboard (Gradio + Plotly)
   - Session list
   - Timeline view
   - Trace tree view
   - Replay controls
   - Reliability metrics
   - Diagnostic suggestions
```

## Storage Schema

### SQLite Tables

```sql
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    agent_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    start_time TEXT NOT NULL,
    end_time TEXT,
    duration_ms REAL,
    event_count INTEGER DEFAULT 0,
    span_count INTEGER DEFAULT 0,
    error_count INTEGER DEFAULT 0,
    tool_call_count INTEGER DEFAULT 0,
    handoff_count INTEGER DEFAULT 0,
    reliability_score REAL,
    summary TEXT,
    tags TEXT DEFAULT '[]',
    metadata_json TEXT DEFAULT '{}'
);

CREATE TABLE spans (
    span_id TEXT PRIMARY KEY,
    parent_span_id TEXT,
    trace_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    name TEXT NOT NULL,
    span_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'created',
    start_time TEXT NOT NULL,
    end_time TEXT,
    duration_ms REAL,
    input_json TEXT,
    output_json TEXT,
    error_json TEXT,
    metadata_json TEXT DEFAULT '{}',
    FOREIGN KEY (session_id) REFERENCES sessions(id)
);

CREATE TABLE events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    agent_id TEXT,
    data_json TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id),
    FOREIGN KEY (span_id) REFERENCES spans(span_id)
);

CREATE INDEX idx_events_session ON events(session_id);
CREATE INDEX idx_events_span ON events(span_id);
CREATE INDEX idx_events_type ON events(event_type);
CREATE INDEX idx_spans_session ON spans(session_id);
CREATE INDEX idx_spans_parent ON spans(parent_span_id);
```

## Replay Engine

The replay engine loads a complete session and allows:

- **step_forward()** — advance one event with state restoration
- **step_backward()** — go back one event
- **seek(event_index)** — jump to arbitrary position
- **get_state()** — current agent state at position
- **diff(before, after)** — state changes between two positions

State is captured via `CheckpointEvent` at decision points. For positions
between checkpoints, the engine replays events from the nearest checkpoint.

## Reliability Analysis

The reliability score is computed as:

```
score = 100 - (
    error_penalty       (0–40 points: severity × count)
  + retry_penalty       (0–20 points: wasted tool calls)
  + latency_penalty     (0–20 points: p95 latency outliers)
  + decision_penalty    (0–20 points: low-confidence decisions)
)
```

Anomaly detection uses z-score on:
- Tool call duration
- Error rate per span type
- Decision confidence variance

LLM-powered diagnostics extract:
1. Error clusters and patterns
2. Decision quality assessment
3. Root cause identification
4. Actionable improvement suggestions

## LLM Provider Chain

For analysis, FlowLens supports free-tier providers with automatic fallback:

1. **DeepSeek** (deepseek-chat) — primary
2. **Gemini** (gemini-2.0-flash) — fallback
3. **Groq** (llama-3.3-70b) — secondary fallback
4. **None** — statistical-only analysis (no LLM needed)

## Multi-Agent Support

Multi-agent workflows are represented as multiple traces within one session.
Handoff events link spans across agents. The dashboard can filter by agent_id
or show the full cross-agent view.

## Integration Points

### Memora Integration

FlowLens instruments Memora at three levels:
1. **Agent level** — wraps `observe()` / `remember()` with memory events
2. **Storage level** — hooks `store()` / `retrieve()` for memory access traces
3. **Compaction level** — records compaction decisions and importance scoring

All integration is optional. FlowLens works standalone without Memora.

### Generic Instrumentation

FlowLens provides decorators and context managers for manual instrumentation:

```python
from flowlens.recorder import session_recorder

with session_recorder("my_agent") as sr:
    sr.record_reasoning("Thinking about the problem...")
    sr.record_tool_call("search", {"query": "..."})
    result = search(...)
    sr.record_tool_result("search", result)
```

## CLI Commands

```
flowlens dashboard             — Launch the Gradio dashboard
flowlens api                   — Launch the FastAPI server
flowlens list                  — List all recorded sessions
flowlens analyze <session_id>  — Run analysis on a session
flowlens export <session_id>   — Export session to JSON
```

## Directory Layout

```
flowlens/
├── pyproject.toml
├── docker-compose.yml
├── Dockerfile
├── Makefile
├── flowlens/
│   ├── __init__.py
│   ├── config.py
│   ├── schema/        # Event models, session, trace
│   ├── recorder/      # Session recording, context management
│   ├── storage/       # SQLite and filesystem backends
│   ├── replay/        # Replay engine
│   ├── analysis/      # Reliability scoring, diagnostics
│   ├── dashboard/     # Gradio UI
│   ├── api/           # FastAPI REST API
│   ├── integrations/  # Memora, Claude SDK
│   ├── llm/           # Free-tier LLM providers
│   └── cli/           # Command-line interface
├── tests/
├── examples/
└── demo/
```
