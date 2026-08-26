# Backlog

## High Priority
- [x] Implement core configuration & versioned YAML prompts (`config/settings.yaml`, `config/prompts/`)
- [x] Implement observability data models, SQLite storage, and tracer (`app/observability/`)
- [x] Implement quality and operational metrics engine ($P_{50}, P_{95}$, tokens, costs, citations, failures, faithfulness)
- [x] Implement hybrid retrieval, cross-encoder reranker, prompt renderer, and generation pipeline with full tracing
- [x] Implement Golden Evaluation Dataset and CI/CD regression gating tool (`evaluation/`)
- [x] Implement REST API endpoints (`app/api/`)
- [x] Implement Interactive Observability Dashboard with Waterfall Trace Inspector & Root-Cause Analyzer (`dashboard/`)
- [x] Write unit & integration test suite (`tests/`)

## Medium Priority
- [x] Add historical metrics aggregation and time-window filtering
- [x] Add Dockerfile and docker-compose configurations
- [x] Add GitHub Actions CI workflow for automated evaluation and regression gating

## Low Priority
- [ ] Advanced visualization themes and export capabilities
- [ ] Custom alert webhooks integration (Slack / PagerDuty)

## Completed
- [x] Initial PRD review and architectural blueprint
- [x] Architecture Decision Records created (`docs/decisions.md` - DEC-001 through DEC-004)
- [x] Tracing & Span Engine with microsecond stage waterfall
- [x] P50/P90/P95/P99 latency calculations
- [x] Token & cost attribution across models
- [x] Sentence-level Faithfulness & Citation Coverage Evaluator
- [x] Interactive Observability Web Dashboard & Live Sandbox
- [x] CI/CD Regression Gate with configurable YAML thresholds
- [x] 15/15 Pytest unit and integration tests passing
- [x] Comprehensive production README.md
