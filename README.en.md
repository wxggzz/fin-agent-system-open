# Financial Research Multi-Agent System

[中文](README.md) | English

> An evidence-first agent system for interbank-market research questions. It connects plan compilation, report retrieval, structured market data, analysis generation, and an auditable runtime into a verifiable path instead of relying on an LLM to answer from memory alone.

> The open-source edition contains code, de-identified or synthetic test corpora, and in-memory market data only. It is for learning, evaluation, and extension. **It is not investment advice**, and the Apache-2.0 license does not grant rights to third-party reports, market data, model services, or trademarks.

## Why this project

General-purpose LLMs can explain concepts. Financial research workloads also need to route evidence-seeking questions to deterministic tools, trace conclusions to current evidence and timestamps, degrade safely, and validate changes with metrics instead of attractive examples.

This repository implements those concerns in a runnable LangGraph system, with optional Elasticsearch, Milvus, MCP, A2A, and FastAPI SSE integrations.

## Capabilities

| Area | Implemented capability |
| --- | --- |
| Orchestration | Function Calling produces a `PlannerProposal`; Pydantic validation, one error-aware retry, and `compile_plan` produce an `ExecutionPlan`. Retrieval and data tasks may fan out and join. |
| Retrieval | A common `Retriever` Protocol supports BM25, Dense, Hybrid, Rerank, Elasticsearch, and Milvus backends. |
| Evidence | Evidence Packs, citation-shape checks, citation coverage, and semantic-support evaluation. Insufficient evidence can trigger a budgeted refinement pass. |
| Tool runtime | Direct and MCP calls enter the same Tool Runtime for plan authorization, context-firewall checks, timeouts, output limits, structured errors, and an append-only Event Ledger. |
| Service layer | FastAPI, node-level SSE streaming, async jobs, anonymous-session cookies, SQLite/Postgres checkpointers, liveness, and readiness probes. |
| Governance | API-key authentication, rate limiting, audit logs, cost budgets, LLM circuit breaking and fallback, Prometheus metrics, and EvalOps release gates. |
| Interoperability | MCP stdio tool servers and A2A Agent Card / JSON-RPC delegation endpoints. |

## Execution path

```text
CLI / FastAPI SSE / MCP / A2A
              |
       PlannerProposal
              |
Pydantic validation + compile_plan
              |
        ExecutionPlan
              |
retrieval -> quality gate -> bounded refinement
              |              |
              +---- data ----+
                     |
                  analysis
                     |
   report with sources and limitations
```

Simple conceptual and out-of-scope questions use the lightweight `quick_answer` route. Questions requiring reports, policy material, or market data use the full evidence path, reserving latency and cost for requests that need it.

## Quick start

### 1. Offline verification

Prerequisites: Python 3.11 and [uv](https://docs.astral.sh/uv/). These commands require no LLM API key, Elasticsearch, Redis, or Postgres.

```bash
git clone https://github.com/wxggzz/fin-agent-system-open.git
cd fin-agent-system-open
uv venv
uv pip install -e ".[dev]"

uv run pytest
uv run ruff check .
uv run python -m src.eval.run_eval
uv run python -m src.eval.run_eval --ablation
uv run python -m src.eval.quality_gate
```

### 2. Configure an LLM and start the service

```bash
cp .env.example .env
# Set LLM_API_KEY and provider-specific LLM_BASE_URL / LLM_MODEL in .env.

uv run python main.py "What is DR007?"
uv run python run_api.py

# In another terminal
curl http://127.0.0.1:8000/health/live
curl http://127.0.0.1:8000/health/ready
```

Open `http://127.0.0.1:8000/` to inspect node-level SSE events. Public defaults are `RETRIEVER_BACKEND=bm25` and `MARKET_DATA_BACKEND=memory`, using the included synthetic corpus and in-memory data.

### Optional integrations

```bash
# A2A capability discovery
curl -s http://127.0.0.1:8000/.well-known/agent-card.json

# A2A JSON-RPC delegation
curl -s http://127.0.0.1:8000/a2a \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":"1","method":"message/send","params":{"message":{"role":"user","parts":[{"kind":"text","text":"What is DR007?"}]}}}'

# Elasticsearch, Milvus, BGE-M3, and PDF ingest
uv pip install -e ".[rag]"
```

See [docs/deploy.md](docs/deploy.md) for deployment and configuration details. Most in-depth project documents are currently written in Chinese.

## Evaluation and evidence

The default offline regression set has 14 queries and 24 sample documents. It is for fast CI-style regression checks, not broad production claims.

| Backend | Recall@5 | MRR | Observation on the sample set |
| --- | ---: | ---: | --- |
| BM25 | 0.69 | 0.68 | Lexical baseline |
| Dense | 0.90 | 0.86 | Best semantic recall |
| Hybrid (RRF) | 0.90 | 0.77 | Tied with Dense on recall |
| Rerank | 0.81 | 0.80 | No stable gain on the small corpus |

The project does not assume that a reranker is always better. It evaluates Recall, MRR, citation structure, evidence support, abstention quality, Agent traces, and budget assertions. A separate test-environment baseline contains 50 de-identified or synthetic documents and 50 queries. Real Elasticsearch evaluations run and are archived only behind explicit environment switches.

- [Evaluation harness and result interpretation](docs/eval.md)
- [RAG, Evidence Pack, and bounded refinement](docs/rag.md)
- [EvalOps release gates](docs/evalops.md)
- [Test-environment baselines and fault drills](docs/test-environment-report.md)

## Design choices

- **The model proposes a plan; the system decides what executes.** The Planner does not freely invoke tools. `compile_plan` validates capabilities and cross-field constraints, merges tasks, and compiles execution topology.
- **Direct is the default business path; MCP is the standard integration path.** Both are covered by the same Tool Runtime so security and audit behavior cannot drift across transports.
- **Refinement has admission controls and budgets.** It is eligible only when candidates are insufficient or a required evidence type is missing, and is bounded by query count, timeout, minimum additions, and outcome telemetry.
- **External data is disabled by default.** Deployers must explicitly enable it and validate licenses and compliance requirements. The public repository contains no raw Provider snapshots.

## Repository layout

| Directory | Purpose |
| --- | --- |
| `src/graph` | LangGraph nodes, graph, and Plan Compiler |
| `src/services` | Retrieval, RAG, market data, caches, and backends |
| `src/runtime` | Tool Runtime, Event Ledger, and Execution Console |
| `src/eval` | Retrieval, generation, trace, and release evaluation |
| `src/api` | FastAPI, SSE, sessions, jobs, and readiness checks |
| `src/security` | Context Firewall, policies, audit, and redaction |
| `tests` | Offline unit and integration tests; Provider fixtures are synthetic |
| `data` | Sample, de-identified, or synthetic evaluation data |

## Status and boundaries

| Verified | Not claimed |
| --- | --- |
| Offline tests for retrieval, citations, generation, traces, security, and runtime invariants | Generalized quality on large real-world research corpora |
| Local and test-environment integrations and fault-drill plans for ES, Redis, Postgres, and workers | Online SLO, capacity, backup-recovery, or multi-region HA acceptance |
| Replaceable retrieval backends, structured data tools, and an auditable execution path | Coverage of all financial-market data or any trade-execution capability |

This is a production-minded implementation for a test environment and engineering learning. It should not be presented as an already-commercialized financial product.

## Documentation, contribution, license, and security

- [Multi-agent, MCP, and retrieval contracts](docs/phase2.md)
- [HTTP/SSE, sessions, and async jobs](docs/api.md)
- [Tool Runtime and Event Ledger](docs/runtime-harness.md)
- [Context Firewall and security evaluation](docs/security.md)
- [Logs, traces, metrics, and cost observability](docs/observability.md)
- [Architecture decisions](docs/adr.md) and [roadmap](docs/roadmap.md)
- [Contributing](CONTRIBUTING.md), [security reports](SECURITY.md), [usage and data boundary](NOTICE), and [Apache License 2.0](LICENSE)
