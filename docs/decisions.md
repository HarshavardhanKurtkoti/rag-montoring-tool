# Architecture & Technical Decisions

## DEC-001 — Dual-Layer Tracing Architecture (Local SQLite/JSON + Langfuse SDK)

Date: 2026-08-25
Status: Accepted

### Decision
Implement a unified `Tracer` abstraction that persists structured traces, spans, and metrics to a fast local SQLite database with JSON columns by default, while supporting asynchronous streaming to Langfuse when `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` environment variables are provided.

### Why
Production systems must operate reliably in offline/air-gapped CI/CD environments and local development without mandatory external SaaS dependencies, while also easily connecting to enterprise-grade tracing platforms like Langfuse in production.

### Alternatives Considered
- *Langfuse-only*: Requires live internet connection and external credentials for all unit tests and local CLI runs.
- *OpenTelemetry only*: High setup overhead and complex collector setup for simple local inspection.

### Trade-offs
Maintains a lightweight local persistence layer in addition to remote tracing logic.

### Consequences
Zero-configuration local testing works immediately out of the box with fast query capabilities, while full SaaS tracing is supported seamlessly.

---

## DEC-002 — Hybrid Retrieval with Reciprocal Rank Fusion (RRF) and Cross-Encoder Reranking

Date: 2026-08-25
Status: Accepted

### Decision
Implement hybrid retrieval combining Dense Vector embeddings (cosine similarity) and Sparse Keyword search (BM25 via `rank-bm25`), fused using Reciprocal Rank Fusion (RRF), followed by a deterministic cross-encoder / score-based reranking stage that outputs explicit rank transitions (`rank_before` vs `rank_after`).

### Why
Production RAG systems suffer when keywords are missed or semantic nuances are dropped. Auditing both the pre-rerank and post-rerank stages is essential to diagnose retrieval failures vs reranking distortions.

### Alternatives Considered
- *Dense-only retrieval*: Poor exact keyword/acronym matching.
- *BM25-only*: Poor semantic understanding of synonyms.

### Trade-offs
Slightly higher retrieval latency compared to single-index retrieval, compensated by higher recall and granular reranker observability.

### Consequences
Traces capture detailed pre-rerank candidate scores, reranker cross-encoder scores, and rank displacement metrics.

---

## DEC-003 — Strict Prompt and Configuration Versioning

Date: 2026-08-25
Status: Accepted

### Decision
Decouple prompt templates and system configurations into versioned YAML files (`config/prompts/answer_v1.yaml`, `answer_v2.yaml`, `answer_v3.yaml` and `config/settings.yaml`). Every trace, evaluation run, and metric record must strictly log the active `prompt_version` and `config_hash`.

### Why
Prompt and hyperparameter changes directly alter system quality. Tracking version identifiers in every span enables historical correlation between prompt iterations and quality drops.

### Alternatives Considered
- *In-code string templates*: Impossible to version or diff reliably without code deploys.
- *Database-stored prompts*: Adds DB dependency for configuration management and complicates CI regression testing.

### Trade-offs
Prompts must adhere to a structured schema with variable placeholders and system/user message templates.

### Consequences
Makes root-cause degradation analysis immediate and reproducible across commits and CI runs.

---

## DEC-004 — Automated CI/CD Regression Gating with Configurable YAML Thresholds

Date: 2026-08-25
Status: Accepted

### Decision
Implement a CLI tool `evaluation/regression_gate.py` that executes a curated Golden Evaluation Dataset against the current pipeline, computes Faithfulness, Citation Coverage, $P_{50}/P_{95}$ Latency, and Cost, compares them against `evaluation/thresholds.yaml`, and exits with code 1 (FAIL) if thresholds are violated.

### Why
Ensures that prompt changes, retrieval adjustments, or model updates cannot be merged into production if they cause unfaithful generation, citation drops, or latency regressions.

### Alternatives Considered
- *Manual QA testing*: Slow, subjective, and prone to silent regressions.
- *Hardcoded python thresholds*: Difficult for platform operators to tune without code changes.

### Trade-offs
CI builds take slightly longer to run evaluation over the dataset.

### Consequences
Automated quality enforcement in pull requests, giving engineering teams high confidence before deployment.

---

## DEC-005 — Mnemora Production RAG Monitoring, Remote Adapter & Telemetry Ingestion

Date: 2026-08-26
Status: Accepted

### Decision
Extend the observability platform with first-class support for monitoring the live [Mnemora RAG system](https://mnemora-rag.vercel.app/):
1. **Remote Pipeline Adapter (`MnemoraClient` & `MnemoraRemotePipeline`)**: Probes Mnemora's microservices topology (`/system/diagnostics`, `/health/services`, `/stats/overview`), executes test queries across Mnemora's 4-stage hybrid pipeline (`/query` and `/retrieval/inspect`), and generates high-resolution distributed traces.
2. **Live Telemetry Ingestion API (`POST /api/telemetry` & `POST /api/traces/ingest`)**: Ingests real-time queries and performance telemetry from Mnemora's production instances, calculates sentence-level faithfulness, extracts citations, and computes token costs in real time.
3. **Remote CI/CD Quality Gating**: Allows evaluating golden benchmark datasets directly against live Mnemora backend deployments.

### Why
Mnemora's frontend is hosted on Vercel (`https://mnemora-rag.vercel.app`), while the backend runs on cloud infrastructure. Enabling dual active probing and passive telemetry streaming provides full end-to-end observability without imposing latency on production users.

### Alternatives Considered
- *In-process monitoring only*: Cannot observe remote multi-instance deployments or external Vercel frontends.
- *Heavy APM agents (Datadog/NewRelic only)*: Expensive, lack RAG-specific domain metrics (e.g. claim-by-claim Faithfulness, Reciprocal Rank Fusion auditing, Cross-Encoder rank displacement).

### Consequences
Enables unified observability, real-time alerting, and automated CI regression gating across both local testing and live production Mnemora deployments.

