
# Project 3 — Production RAG Monitoring & Observability System

## 1. Project Overview

### Project Name

**Production RAG Monitoring & Observability Platform**

### Core Idea

Take the **Production-Grade RAG application from Project 1** and build a comprehensive **monitoring, tracing, evaluation, and regression-gating layer** around it.

The goal is not to build another chatbot.

The goal is to answer questions such as:

* What happened during a particular RAG request?
* Which documents/chunks were retrieved?
* Which chunks were actually passed to the reranker?
* How did the reranker reorder them?
* What prompt was sent to the LLM?
* What answer did the LLM generate?
* How many tokens were consumed?
* How long did each stage take?
* How much did the request cost?
* Was the answer properly grounded in retrieved evidence?
* Is RAG quality getting worse over time?
* Did a recent code or prompt change reduce faithfulness?
* Why did the system fail?
* Should a new version be allowed into production?

This project demonstrates **AI systems engineering and production thinking**, rather than simply model-building.

---

# 2. Why This Project Matters

A normal RAG portfolio project demonstrates:

```text
Documents
   ↓
Chunking
   ↓
Embeddings
   ↓
Vector Search
   ↓
Reranking
   ↓
LLM
   ↓
Answer
```

This project adds the missing production layer:

```text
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

The source specifically emphasizes that production AI engineering requires understanding **whether the system is working correctly, why it fails, and how to diagnose and fix problems quickly**.

---

# 3. Starting Point

This project assumes that **Project 1 already exists**.

Project 1 should already have:

* Document ingestion
* Document chunking
* Embeddings
* Vector database
* Retrieval
* Hybrid retrieval
* Reranking
* LLM generation
* Citation generation
* Citation enforcement
* Evaluation dataset
* Faithfulness evaluation
* CI-based evaluation

Project 3 does **not** replace those components.

Instead, it wraps observability around them.

---

# 4. Phase 1 — Complete RAG Tracing

## Objective

Instrument every major step of the RAG pipeline.

Every user request should produce a trace that allows you to reconstruct what happened.

The source specifically recommends tools such as:

* LangSmith
* Langfuse
* Braintrust

For this project, **Langfuse is a strong default choice** because the source highlights it as open-source and self-hostable.

---

## Trace Structure

A request should look conceptually like:

```text
RAG Request
│
├── Query
│
├── Retrieval
│   ├── Search query
│   ├── Retrieved chunks
│   └── Retrieval scores
│
├── Reranking
│   ├── Input chunks
│   ├── Reranker scores
│   └── Final ranking
│
├── Prompt Construction
│   ├── System prompt
│   ├── User query
│   └── Retrieved context
│
├── LLM Generation
│   ├── Model
│   ├── Input tokens
│   ├── Output tokens
│   ├── Latency
│   └── Response
│
└── Final Answer
    ├── Answer
    ├── Citations
    └── Grounding information
```

---

# 5. What Must Be Traced

For every request, capture:

### Request information

* Request ID
* User query
* Timestamp
* Application/version identifier

### Retrieval information

* Query sent to retrieval
* Retrieved chunks
* Chunk/document IDs
* Retrieval scores
* Retrieval method
* Number of retrieved chunks

### Reranking information

* Chunks received by reranker
* Original ranking
* Reranker scores
* Final ranking

### Prompt information

* Prompt version
* System prompt
* User prompt
* Retrieved context
* Prompt configuration

### LLM information

* Model name
* Input tokens
* Output tokens
* Total tokens
* Response latency
* Generated response

### Final response

* Generated answer
* Citations
* Citation coverage
* Whether the answer was supported
* Whether the system refused to answer

---

# 6. Phase 2 — Quality and Operational Metrics

The second phase moves beyond simply seeing individual traces.

Now the system needs to understand how its quality and performance change **over time**.

---

## 6.1 Latency

Do not only calculate average latency.

Track:

```text
P50 latency
P95 latency
```

### P50

Represents the typical request.

### P95

Shows the slower requests and helps expose bad tail performance.

For example:

```text
P50 = 1.2 seconds
P95 = 4.8 seconds
```

This is much more useful than saying:

```text
Average = 1.7 seconds
```

because the average can hide poor worst-case behavior.

---

# 7. Cost Per Request

Track the estimated cost of every RAG request.

The system should capture:

```text
Input tokens
Output tokens
Total tokens
Model
Estimated cost
```

Then calculate:

```text
Cost per request
Cost per day
Cost per 1,000 requests
```

This makes it possible to answer:

> "How expensive is our RAG system to operate?"

---

# 8. Citation Coverage

Track the percentage of generated answers that are properly supported by retrieved evidence.

Example:

```text
Total answers:       1,000
Supported answers:     930

Citation Coverage:
93%
```

This becomes an important quality indicator.

---

# 9. Failure Rate

Track how frequently the system fails.

Failure categories could include:

```text
Retrieval failure
Reranking failure
LLM failure
Timeout
Invalid response
Unsupported answer
Citation failure
Application error
```

Example:

```text
Total requests: 10,000

Successful:       9,650
Failed:             350

Failure rate = 3.5%
```

---

# 10. Faithfulness

Faithfulness answers:

> Are the claims generated by the LLM actually supported by the retrieved chunks?

This is one of the most important metrics in the project.

For example:

```text
Retrieved Context:
"Python was released in 1991."

Generated Answer:
"Python was released in 1991."

→ Faithful
```

But:

```text
Retrieved Context:
"Python was released in 1991."

Generated Answer:
"Python was created by Microsoft in 1989."

→ Not faithful
```

The monitoring system should track faithfulness over time.

---

# 11. Dashboard

Build a monitoring dashboard where you can inspect the system's health.

At minimum, expose:

```text
RAG SYSTEM HEALTH
────────────────────────────

Requests
1,284

P50 Latency
1.24 sec

P95 Latency
4.31 sec

Average Cost
$0.004/request

Citation Coverage
94.2%

Faithfulness
91.7%

Failure Rate
2.1%
```

And historical charts:

```text
Faithfulness over time
Latency over time
Cost over time
Failure rate over time
Citation coverage over time
```

---

# 12. The Critical Production Scenario

The source gives an important practical goal for this project:

Someone should be able to ask:

> "What happened when quality degraded last Tuesday?"

And you should be able to:

1. Open the monitoring dashboard.
2. Identify the quality degradation.
3. Determine when it started.
4. Identify affected requests.
5. Inspect traces.
6. See retrieval results.
7. Inspect reranking.
8. Inspect the prompt.
9. Identify the LLM response.
10. Determine the root cause.
11. Identify the code/config/prompt change responsible.
12. Fix the issue.
13. Run the evaluation suite.
14. Verify that quality recovered.

That is the difference between **having an AI application** and **operating an AI system**.

---

# 13. Phase 3 — Regression Gating

This is the final and most important part.

The evaluation dataset created in Project 1 should automatically run in CI.

Conceptually:

```text
Developer changes code
        ↓
Pull Request
        ↓
CI Pipeline
        ↓
Run RAG Evaluation
        ↓
Calculate metrics
        ↓
Compare against thresholds
        ↓
     ┌──┴──┐
     │     │
   PASS   FAIL
     │     │
   Merge  Block
```

---

# 14. Evaluation Metrics

At minimum, regression evaluation should monitor:

### Faithfulness

Does the generated answer remain supported by retrieved evidence?

### Citation coverage

Are answers properly grounded and cited?

### Other RAG quality metrics

Additional metrics can be added depending on Project 1's evaluation setup.

---

# 15. Regression Thresholds

Define explicit thresholds.

Example:

```yaml
evaluation:
  minimum_faithfulness: 0.90
  minimum_citation_coverage: 0.90
```

Then:

```text
Faithfulness = 0.94
Citation Coverage = 0.93

→ PASS
```

But:

```text
Faithfulness = 0.84
Citation Coverage = 0.91

→ FAIL
```

The CI pipeline should prevent the change from being merged.

---

# 16. Prompt Versioning

Prompts must be treated as part of the system architecture.

Do not bury prompts randomly inside application code.

Use versioned configuration.

For example:

```text
config/
└── prompts/
    ├── answer_v1.yaml
    ├── answer_v2.yaml
    └── answer_v3.yaml
```

A trace should record:

```text
Prompt:
answer_v3
```

This makes it possible to correlate:

```text
Prompt v2
    ↓
Faithfulness = 94%

Prompt v3
    ↓
Faithfulness = 81%
```

Now you have evidence that the prompt change caused a regression.

---

# 17. Configuration Versioning

Configuration should also be versioned alongside the code.

Examples:

```text
retrieval_top_k
reranker_top_k
model
temperature
prompt_version
chunk configuration
evaluation thresholds
```

A configuration change can affect AI behavior just as significantly as a code change.

---

# 18. Recommended Technology Stack

Based strictly on the tools suggested in the source:

### Observability

**Langfuse**

Recommended default because it is open-source and can be self-hosted.

Alternatives mentioned:

* LangSmith
* Braintrust

### RAG

Reuse the RAG stack from Project 1.

### Evaluation

Reuse the evaluation framework/dataset from Project 1.

### CI/CD

Use the CI pipeline already established in Project 1.

---

# 19. Suggested Project Architecture

```text
rag-observability/
│
├── app/
│   ├── api/
│   ├── rag/
│   │   ├── retrieval.py
│   │   ├── reranking.py
│   │   ├── prompting.py
│   │   └── generation.py
│   │
│   ├── observability/
│   │   ├── tracing.py
│   │   ├── metrics.py
│   │   ├── costs.py
│   │   └── evaluation.py
│   │
│   └── config/
│       ├── settings.yaml
│       └── prompts/
│
├── evaluation/
│   ├── dataset/
│   ├── evaluate.py
│   └── thresholds.yaml
│
├── dashboard/
│
├── tests/
│
├── .github/
│   └── workflows/
│       └── rag-evaluation.yml
│
├── docs/
│   ├── decisions.md
│   ├── backlog.md
│   └── steps.md
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# 20. Project Documentation Memory System

A particularly useful addition for this project is maintaining exactly three project-memory files.

These are designed so that if development stops for several weeks, you can return and understand exactly where the project stands.

## `docs/decisions.md`

Contains **major architectural and technical decisions**.

Examples:

```markdown
# Decisions

## DEC-001 — Use Langfuse

Date: 2026-08-25

Decision:
Use Langfuse as the primary observability platform.

Why:
It provides tracing capabilities and is open-source/self-hostable.

Alternatives considered:
- LangSmith
- Braintrust

Status:
Accepted
```

Only important decisions should go here.

---

## `docs/backlog.md`

Contains work that still needs to be completed.

Example:

```markdown
# Backlog

## High Priority

- [ ] Instrument retrieval pipeline
- [ ] Instrument reranker
- [ ] Add LLM token tracking
- [ ] Implement P50/P95 latency tracking
- [ ] Add faithfulness monitoring
- [ ] Add citation coverage monitoring
- [ ] Implement CI regression gate

## Medium Priority

- [ ] Add historical dashboard
- [ ] Add cost analytics
- [ ] Add failure categorization

## Low Priority

- [ ] Improve dashboard UI
- [ ] Add additional visualizations
```

Completed items should be moved/marked accordingly.

---

# `docs/steps.md`

This is the **resume point**.

It should always tell you:

```text
What have we completed?
What are we currently doing?
What is the exact next step?
What files were changed?
What remains?
Are there known issues?
What command should be run next?
```

Example:

```markdown
# Current Progress

## Current Phase

Phase 2 — Quality Metrics

## Completed

- [x] Project structure created
- [x] Langfuse configured
- [x] Retrieval tracing implemented
- [x] Reranking tracing implemented

## Currently Working On

P95 latency calculation.

## Next Exact Step

Implement P95 latency aggregation in:

app/observability/metrics.py

## Last Successful Test

pytest tests/test_metrics.py

## Known Issues

Dashboard does not yet display historical latency.

## Resume Here

1. Open `app/observability/metrics.py`
2. Implement P95 calculation.
3. Add unit tests.
4. Run the metrics tests.
5. Update this file.
6. Move to cost tracking.
```

The important rule is:

> **`steps.md` must always describe the exact state of the project at the end of every meaningful development session.**

---

# 21. Definition of Done

The project is complete when:

* [ ] Every RAG request produces a trace.
* [ ] Retrieval is observable.
* [ ] Reranking is observable.
* [ ] Prompt versions are recorded.
* [ ] LLM calls are observable.
* [ ] Token usage is tracked.
* [ ] Latency is tracked.
* [ ] P50 latency is available.
* [ ] P95 latency is available.
* [ ] Cost per request is tracked.
* [ ] Citation coverage is tracked.
* [ ] Failure rate is tracked.
* [ ] Faithfulness is tracked.
* [ ] Historical metrics can be inspected.
* [ ] Evaluation dataset runs automatically.
* [ ] CI evaluates RAG quality.
* [ ] Faithfulness has a defined threshold.
* [ ] Citation coverage has a defined threshold.
* [ ] Regression causes CI failure.
* [ ] Prompts are versioned.
* [ ] Configuration is versioned.
* [ ] Major architectural decisions are documented.
* [ ] Backlog is maintained.
* [ ] `steps.md` always contains the current resume point.
* [ ] README explains the architecture and production rationale.

---

# 22. What This Project Demonstrates on a Resume

This project demonstrates that you understand more than:

> "I know how to call an LLM."

It demonstrates:

* AI observability
* Distributed tracing concepts
* RAG monitoring
* LLM evaluation
* Production metrics
* Latency analysis
* Cost tracking
* Failure analysis
* Prompt versioning
* Regression testing
* CI/CD quality gates
* Production debugging
* AI reliability engineering
* System-level AI engineering

The key message is:

**You don't just build AI systems. You know how to operate and improve them.**

---

# 23. ANTIGRAVITY MASTER PROMPT

Use the following as the main prompt when asking Antigravity to build the project.

---

## Role

You are a senior AI platform engineer and production ML engineer.

Your task is to build a **Production RAG Monitoring & Observability Platform**.

This is **Project 3** of a larger AI engineering portfolio.

The starting point is an existing production-grade RAG application from Project 1.

Your responsibility is NOT to blindly rewrite the RAG system.

Your responsibility is to add a complete **observability, monitoring, evaluation, and regression-gating layer** around the existing RAG pipeline.

---

## Primary Goal

Build a system where every RAG request can be traced and analyzed from beginning to end.

For every request, I must be able to understand:

1. What query was received?
2. What documents/chunks were retrieved?
3. What retrieval scores were produced?
4. How did the reranker reorder the chunks?
5. What prompt was sent to the LLM?
6. Which prompt version was used?
7. Which model was used?
8. How many tokens were consumed?
9. How long did every stage take?
10. What answer was generated?
11. What citations were returned?
12. Was the answer grounded?
13. Did the request fail?
14. What did it cost?
15. Can the request be reproduced/debugged?

---

## Engineering Principles

Follow these principles throughout implementation:

### 1. Do not over-engineer

Build the smallest production-quality implementation necessary.

### 2. Do not hide decisions

Whenever an important architectural or technical decision is made, document it in:

`docs/decisions.md`

Include:

* Decision
* Reason
* Alternatives
* Trade-offs
* Consequences
* Status

### 3. Maintain a backlog

All unfinished work must be tracked in:

`docs/backlog.md`

### 4. Maintain resumability

After every meaningful implementation step, update:

`docs/steps.md`

This file must allow another developer to resume the project without asking what happened previously.

### 5. Never pretend something is complete

Only mark something complete after it has been implemented and tested.

### 6. Prefer measurable behavior

Whenever possible, expose metrics instead of making qualitative claims.

---

# Required Documentation Files

Create:

```text
docs/
├── decisions.md
├── backlog.md
└── steps.md
```

These three files are mandatory.

---

# `decisions.md` Rules

Record only meaningful architectural or technical decisions.

Use this format:

```markdown
# Architecture & Technical Decisions

## DEC-001 — <Decision>

Date:
Status:

### Decision

<what was decided>

### Why

<why>

### Alternatives Considered

- ...
- ...

### Trade-offs

- ...

### Consequences

- ...
```

Do not fill this file with trivial implementation details.

---

# `backlog.md` Rules

Organize work into:

```markdown
# Backlog

## High Priority

## Medium Priority

## Low Priority

## Completed
```

Use Markdown checkboxes.

Example:

```markdown
- [ ] Implement retrieval tracing
- [ ] Implement reranker tracing
```

Move completed tasks to the Completed section.

---

# `steps.md` Rules

This is the most important project continuity file.

Always maintain:

```markdown
# Current Project State

## Current Phase

## Current Objective

## Completed

## Currently Working On

## Last Completed Step

## Next Exact Step

## Files Changed

## Tests Run

## Test Results

## Known Issues

## Blockers

## Resume Instructions
```

At any point, another developer should be able to open this file and continue the project.

The `Next Exact Step` must be concrete.

Bad:

```text
Continue observability.
```

Good:

```text
Open app/observability/metrics.py and implement P95 latency aggregation.
Then add tests in tests/test_metrics.py.
Run pytest tests/test_metrics.py.
```

---

# Phase 1 — Tracing

Instrument the complete RAG pipeline.

Trace:

```text
Request
 ↓
Retrieval
 ↓
Reranking
 ↓
Prompt Construction
 ↓
LLM
 ↓
Final Response
```

Capture:

### Request

* request ID
* query
* timestamp

### Retrieval

* retrieved chunks
* document IDs
* scores
* retrieval method
* top-k

### Reranking

* input chunks
* original scores
* reranker scores
* final ranking

### Prompt

* prompt version
* system prompt
* user prompt
* context

### LLM

* model
* input tokens
* output tokens
* total tokens
* latency
* response

### Final result

* answer
* citations
* grounding status

Use Langfuse as the default observability platform unless the existing project already uses another compatible system.

If another system is already present, do not unnecessarily replace it.

---

# Phase 2 — Metrics

Implement metrics for:

## Latency

Track:

* total latency
* retrieval latency
* reranking latency
* prompt construction latency
* LLM latency
* P50 latency
* P95 latency

Do NOT rely only on average latency.

---

## Token Usage

Track:

* input tokens
* output tokens
* total tokens

---

## Cost

Implement estimated:

* cost per request
* cost by model
* aggregate cost

Make pricing configurable rather than hard-coded throughout the application.

---

## Citation Coverage

Calculate:

```text
supported/cited answers
-----------------------
total answers
```

Expose this as a percentage.

---

## Faithfulness

Track whether generated claims are supported by retrieved context.

Reuse the evaluation mechanism from Project 1 wherever possible.

Do not create an unrelated evaluation system if Project 1 already provides one.

---

## Failure Rate

Track:

* application failures
* retrieval failures
* reranking failures
* LLM failures
* timeouts
* unsupported responses
* citation failures

Use meaningful error categories.

---

# Phase 3 — Dashboard

Create a dashboard showing:

* Request count
* P50 latency
* P95 latency
* Failure rate
* Citation coverage
* Faithfulness
* Cost/request
* Token usage

Also provide historical views for:

* latency
* faithfulness
* citation coverage
* cost
* failures

The dashboard should make it possible to investigate quality degradation over time.

---

# Phase 4 — Evaluation and Regression Gating

Reuse Project 1's golden evaluation dataset.

Run it automatically in CI.

The pipeline must:

1. Load evaluation dataset.
2. Execute RAG pipeline.
3. Calculate evaluation metrics.
4. Compare metrics against thresholds.
5. Fail CI if thresholds are violated.

Example:

```yaml
evaluation:
  minimum_faithfulness: 0.90
  minimum_citation_coverage: 0.90
```

The thresholds must be configurable.

Do not hard-code thresholds in Python.

---

# Prompt Versioning

Prompts must be stored separately from business logic.

Example:

```text
config/
└── prompts/
    ├── answer_v1.yaml
    └── answer_v2.yaml
```

Every RAG trace must record which prompt version generated the response.

A prompt modification must therefore be observable as a system change.

---

# Configuration Versioning

Version important RAG configuration alongside the application.

Examples:

* model
* temperature
* top-k
* reranker configuration
* prompt version
* evaluation thresholds

Do not scatter configuration throughout the codebase.

---

# CI/CD

Add a CI workflow that runs:

```text
Tests
 ↓
RAG Evaluation
 ↓
Metric Comparison
 ↓
Regression Gate
 ↓
PASS → Allow merge

FAIL → Block merge
```

Make the CI output easy to understand.

If the build fails, print something like:

```text
RAG QUALITY REGRESSION

Faithfulness:
Expected >= 0.90
Actual   = 0.83
Status   = FAIL

Citation Coverage:
Expected >= 0.90
Actual   = 0.94
Status   = PASS

Merge blocked.
```

---

# Testing Requirements

Write tests for:

* tracing
* metric calculations
* P50
* P95
* token accounting
* cost calculation
* citation coverage
* failure classification
* evaluation threshold checking
* regression detection

Do not only test the happy path.

Include failure cases.

---

# Production Debugging Scenario

Create a reproducible way to investigate a request.

Given a request ID, the developer should be able to inspect:

```text
Request
 ↓
Retrieved chunks
 ↓
Reranking
 ↓
Prompt
 ↓
LLM
 ↓
Answer
 ↓
Citations
 ↓
Metrics
```

The system should make root-cause analysis possible.

---

# Project Structure

Use a clean structure similar to:

```text
rag-observability/
│
├── app/
│   ├── api/
│   ├── rag/
│   ├── observability/
│   └── config/
│
├── evaluation/
│
├── dashboard/
│
├── tests/
│
├── docs/
│   ├── decisions.md
│   ├── backlog.md
│   └── steps.md
│
├── .github/
│   └── workflows/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

Adapt this structure to the existing repository instead of destroying an existing architecture.

---

# Important Development Rule

Work incrementally.

Do NOT attempt to implement the entire project in one giant change.

Use this order:

```text
1. Inspect existing RAG application
2. Understand architecture
3. Document initial architecture decision
4. Create project documentation files
5. Instrument request tracing
6. Instrument retrieval
7. Instrument reranking
8. Instrument prompt generation
9. Instrument LLM calls
10. Add token tracking
11. Add latency metrics
12. Add P50/P95
13. Add cost tracking
14. Add citation coverage
15. Add faithfulness tracking
16. Add failure tracking
17. Build dashboard
18. Integrate evaluation dataset
19. Implement CI regression gate
20. Add tests
21. Update README
22. Perform complete end-to-end test
23. Update steps.md with final state
```

After every major step:

1. Test the implementation.
2. Update `docs/steps.md`.
3. Update `docs/backlog.md`.
4. Update `docs/decisions.md` if a meaningful decision was made.

---

# Final Deliverables

The final project must contain:

### Working system

A RAG application with complete observability.

### Tracing

Full request-level traces.

### Metrics

* P50
* P95
* tokens
* cost
* citation coverage
* faithfulness
* failure rate

### Dashboard

Historical monitoring and system health.

### Evaluation

Automated RAG quality evaluation.

### CI Regression Gate

Quality regressions automatically fail CI.

### Versioning

Prompt and configuration versioning.

### Documentation

```text
docs/
├── decisions.md
├── backlog.md
└── steps.md
```

### README

The README must explain:

* Problem
* Architecture
* Why observability matters
* Technology choices
* Metrics
* Dashboard
* Evaluation
* CI regression gating
* How to run locally
* How to run tests
* Example traces
* Example failure investigation
* Production engineering lessons

---

# Definition of Done

Do not declare the project complete until:

* Every RAG request can be traced.
* Retrieval is observable.
* Reranking is observable.
* Prompt versions are observable.
* LLM calls are observable.
* Token usage is tracked.
* P50 is tracked.
* P95 is tracked.
* Cost is tracked.
* Citation coverage is tracked.
* Faithfulness is tracked.
* Failure rate is tracked.
* Dashboard exists.
* Historical metrics can be inspected.
* Evaluation runs automatically.
* CI regression gating works.
* Prompt/configuration versions are tracked.
* Tests pass.
* `decisions.md` documents major decisions.
* `backlog.md` accurately reflects remaining work.
* `steps.md` accurately describes the exact current state.
* README is complete.

Most importantly:

**The system must make it possible to answer:**

> "What happened when RAG quality degraded, why did it happen, and how do we prove that the fix actually worked?"

That is the central purpose of this project.
