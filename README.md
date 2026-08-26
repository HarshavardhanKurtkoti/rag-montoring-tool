# Production RAG Monitoring & Observability Platform

[![CI/CD Regression Gate](https://img.shields.io/badge/CI%2FCD-Quality%20Gate%20Passing-emerald.svg)](#)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](#)

> **Enterprise AI Systems Engineering:** An end-to-end monitoring, distributed tracing, automated evaluation, and CI/CD quality-gating platform built around a production RAG pipeline.

---

## 1. Executive Summary & Production Rationale

Most RAG portfolio projects demonstrate a static sequence: `Chunking → Embeddings → Vector Search → LLM`. 

In production, however, **having an AI application is not enough—you must be able to operate, diagnose, and maintain reliability over time**. When quality drops, production engineers must be able to answer:

- *Which exact chunks were retrieved vs passed to the reranker?*
- *How did the cross-encoder reranker reorder them?*
- *Which prompt version was rendered and sent to the LLM?*
- *What were the token counts, cost, and $P_{50}/P_{95}$ latencies?*
- *Are generated claims strictly entailed by the context (Faithfulness)?*
- *Did a developer's prompt tweak or configuration change silently break citation coverage?*
- *Why did the system fail, and how do we prevent degraded versions from merging to main?*

This project delivers the complete production observability and automated regression-gating layer that answers these questions.

```
                         ┌──────────────────────────┐
                         │ Monitoring & Observability│
                         └────────────┬─────────────┘
                                      │
Documents → Retrieval → Reranking → LLM → Answer
                │           │         │       │
                └───────────┴─────────┴───────┘
                            │
                     Trace everything
                            │
              ┌─────────────┴─────────────┐
              │                           │
        Quality Metrics              Performance
              │                           │
        Faithfulness                  P50/P95
        Citation Coverage             Latency
        Failure Rate                  Token Usage
        Regression                    Cost
              │
              └─────────────┬─────────────┘
                            │
                     Evaluation Dataset
                            │
                     CI/CD Regression Gate
                            │
                 ┌──────────┴──────────┐
                 │                     │
              PASS                    FAIL
                 │                     │
             Merge                  Block
```

---

## 2. System Architecture

```
rag-observability/
├── app/
│   ├── api/                    # FastAPI REST API endpoints
│   ├── rag/                    # Production RAG pipeline
│   │   ├── retrieval.py        # Hybrid search (Dense Vector + BM25 + RRF)
│   │   ├── reranking.py        # Cross-encoder joint-attention reranker
│   │   ├── prompting.py        # Versioned prompt template engine
│   │   ├── generation.py       # Multi-provider LLM client with cost tracking
│   │   └── pipeline.py         # End-to-end orchestrator with trace spans
│   ├── observability/          # Observability & Tracing core
│   │   ├── models.py           # Pydantic schemas (Trace, Span, Metrics, Eval)
│   │   ├── tracing.py          # Unified tracer (SQLite + Langfuse support)
│   │   ├── store.py            # SQLite persistent trace & metric store
│   │   ├── costs.py            # Token pricing table & per-request accounting
│   │   ├── evaluator.py        # Faithfulness & citation coverage evaluator
│   │   └── metrics.py          # Percentile algorithms (P50/P95) & regression checks
│   └── config/
│       ├── settings.yaml       # System settings, model pricing, thresholds
│       └── prompts/
│           ├── answer_v1.yaml  # Baseline prompt
│           ├── answer_v2.yaml  # Production prompt (strict grounding & citations)
│           └── answer_v3.yaml  # Degraded prompt (for regression demonstration)
├── evaluation/
│   ├── dataset/
│   │   └── golden_eval_dataset.json  # Curated evaluation benchmark
│   ├── evaluate.py             # Automated dataset evaluation runner
│   ├── thresholds.yaml         # Configurable CI regression gating thresholds
│   └── regression_gate.py      # Standalone CI/CD quality gate CLI
├── dashboard/                  # Interactive observability web application
│   └── static/                 # Glassmorphic dark UI, Chart.js visualizers
├── tests/                      # Pytest automated test suite (15 passing tests)
├── .github/workflows/          # GitHub Actions CI workflow
├── docs/                       # Mandatory project memory system
│   ├── decisions.md            # Architectural Decision Records (ADRs)
│   ├── backlog.md              # Prioritized task backlog
│   └── steps.md                # Real-time state & resume point
├── Dockerfile                  # Production container image
├── docker-compose.yml          # Container orchestration
└── requirements.txt            # Python dependencies
```

---

## 3. Key Capabilities

### 🔍 Request-Level Distributed Tracing
Every request generates a comprehensive `Trace` containing nested microsecond-precision `Span` objects:
- **Retrieval Span**: Query, dense similarity scores, BM25 scores, Reciprocal Rank Fusion ($k=60$) scores, and chunk candidate IDs.
- **Reranking Span**: Cross-encoder joint-attention scores and explicit rank displacements (`initial_rank` $\rightarrow$ `final_rank`).
- **Prompt Construction Span**: Active `prompt_version`, injected context blocks with document tags, rendered system and user prompts.
- **LLM Generation Span**: Token counts (prompt + completion), latency, output text preview, model pricing attribution.
- **Evaluation Span**: Claim-by-claim faithfulness score, verified citations, ungrounded claim warnings, failure classification.

### ⏱️ Production Performance & Cost Metrics
- **Percentile Latency**: Exact $P_{50}, P_{90}, P_{95}, P_{99}$ latency tracking (avoiding misleading averages).
- **Token Accounting & Cost Attribution**: Configurable model pricing table (`settings.yaml`) calculating exact costs per query, per model, and per 1,000 requests.
- **Failure Classification**: Categorized errors (`RETRIEVAL_EMPTY`, `RERANKER_ERROR`, `LLM_TIMEOUT`, `UNFAITHFUL_ANSWER`, `CITATION_MISSING`, `APPLICATION_ERROR`).

### 🎯 Faithfulness & Citation Enforcement
- **Sentence-Level Faithfulness Scoring**: Decomposes answers into claims and verifies entailment against retrieved context.
- **Citation Coverage Calculation**: Verifies that every factual assertion is linked to an explicit `[Doc: chunk_id]` citation tag.
- **Safe Refusals**: Properly recognizes and rewards honest model refusals when context lacks sufficient information.

### 🛡️ Automated CI/CD Regression Gate
- **Executable CLI (`evaluation/regression_gate.py`)**: Runs the golden evaluation dataset, checks against `evaluation/thresholds.yaml`, and blocks merges (exit code `1`) if quality drops.
- **GitHub Actions Workflow**: Automatically runs on every pull request.

---

## 4. The Critical Production Scenario: *"What Happened Last Tuesday?"*

A critical test of production AI systems engineering is diagnosing unexpected quality degradations:

```
Scenario: A developer switches the production prompt from answer_v2.yaml to answer_v3.yaml.
```

### 14-Step Incident Resolution Walkthrough:
1. **Detection**: Open the monitoring dashboard; notice Faithfulness drops from $100\%$ to $0\%$, and Citation Coverage collapses.
2. **Time Isolation**: Identify the timestamp when the regression started.
3. **Filter Requests**: Search traces by prompt version `answer_v3`.
4. **Inspect Waterfall**: Open the deep-dive trace modal for an unfaithful request.
5. **Verify Retrieval**: Confirm hybrid search retrieved the correct chunks (`chunk_rag_06`, score: `0.95`).
6. **Verify Reranking**: Confirm cross-encoder gave top score (`0.98`) to `chunk_rag_06`.
7. **Inspect Prompt Span**: Observe that `answer_v3` system prompt instructed the model to ignore citations and speculate creatively.
8. **Inspect LLM Span**: Observe that the model hallucinated facts not present in the retrieved chunks.
9. **Root Cause Confirmed**: An ungrounded prompt configuration change caused hallucination and dropped citations.
10. **Revert Change**: Switch default prompt back to `answer_v2.yaml`.
11. **Run Local Regression Gate**:
    ```bash
    python evaluation/regression_gate.py --prompt-version answer_v2
    ```
12. **Verify Output**: Regression gate outputs `[PASS] - All quality thresholds satisfied`.
13. **Push Fix**: Push commit to branch.
14. **CI Confirmation**: GitHub Actions automated quality gate validates thresholds and allows PR merge.

---

## 5. Quickstart & Local Setup

### Prerequisites
- Python 3.10+
- Git

### Installation
```bash
# Clone repository
git clone <repo-url>
cd prod_rag_monitoring

# Install dependencies
python -m pip install -r requirements.txt
```

### Running the Platform & Dashboard
```bash
# Start FastAPI application and interactive dashboard
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser and navigate to:
```
http://127.0.0.1:8000/dashboard/
```

---

## 6. Running the CI/CD Regression Gate

Test the production prompt (`answer_v2`):
```bash
python evaluation/regression_gate.py --prompt-version answer_v2
```
*Output:*
```
======================================================================
           PRODUCTION RAG CI/CD QUALITY REGRESSION GATE           
======================================================================
Prompt Version : answer_v2
Model          : gpt-4o-mini
Total Samples  : 8
Passed Samples : 8 / 8
----------------------------------------------------------------------
METRIC                    | EXPECTED     | ACTUAL       | STATUS  
----------------------------------------------------------------------
Faithfulness              | >= 0.9       | 1.0000       | PASS    
Citation Coverage         | >= 0.85      | 1.0000       | PASS    
P95 Latency (ms)          | <= 3500.0    | 22.8         | PASS    
P50 Latency (ms)          | info         | 20.8         | INFO    
Failure Rate              | <= 5.0%      | 0.00%        | PASS    
Avg Cost / Query          | <= $0.005    | $0.000064    | PASS    
======================================================================
>> OVERALL STATUS: [PASS] - All quality thresholds satisfied. Merge allowed.
======================================================================
```

Test the degraded prompt (`answer_v3`) to verify CI blocking:
```bash
python evaluation/regression_gate.py --prompt-version answer_v3
```
*Output:*
```
======================================================================
>> OVERALL STATUS: [FAIL] - QUALITY REGRESSION DETECTED!
>> Root causes:
   * Faithfulness regression: 0.0000 < threshold 0.90
   * Citation coverage regression: 0.0000 < threshold 0.85
   * Failure rate exceeded: 100.00% > threshold 5.0%
>> MERGE BLOCKED: Please revert or fix the prompt/pipeline changes.
======================================================================
```

---

## 7. Running Automated Tests

```bash
python -m pytest tests/ -v
```

All 15 tests cover:
- Microsecond span lifecycle and trace nesting
- SQLite persistence, retrieval, and search filters
- Percentile algorithms ($P_{50}, P_{90}, P_{95}, P_{99}$)
- Token counting and multi-model cost calculations
- Sentence-level claim extraction, faithfulness, and citation coverage
- End-to-end RAG pipeline execution
- Automated CI threshold pass and fail detection

---

## 8. Docker Deployment

```bash
# Build and start via Docker Compose
docker-compose up --build -d

# Check container logs
docker-compose logs -f
```

---

## 9. Project Memory Documentation

In accordance with production AI engineering standards, this repository maintains three project-continuity documents:

- **[`docs/decisions.md`](docs/decisions.md)**: Architectural Decision Records (ADRs) capturing design rationales, trade-offs, and alternatives.
- **[`docs/backlog.md`](docs/backlog.md)**: Prioritized backlog of high, medium, and low-priority tasks.
- **[`docs/steps.md`](docs/steps.md)**: Live state tracking and exact resume instructions.
