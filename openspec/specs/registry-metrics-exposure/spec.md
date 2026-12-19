# registry-metrics-exposure Specification

## Purpose

Expose existing model-performance evidence without inventing scores, retraining models or reopening the consumed final-test evaluation.

## Requirements

### Requirement: Source-backed model metrics
GET `/metrics` SHALL return JSON for configured models, combining current availability with recorded performance only when the evidence can be matched to the model version and frozen decision rule. Each metric record SHALL identify its evaluation_id, model version, split, decision rule and source artifact digest. It SHALL distinguish model unavailability from missing/incompatible metric evidence and SHALL NOT substitute hard-coded scores or another model's metrics.

#### Scenario: Verified historical metrics
- **WHEN** recorded metrics match the configured model identity and frozen decision rule
- **THEN** the response identifies the historical evaluation and exact source digest alongside its performance values

#### Scenario: Missing or incompatible evidence
- **WHEN** a configured model lacks matching recorded metrics
- **THEN** metrics status is unavailable with an actionable reason and no fabricated performance values

### Requirement: Read-only evidence access
Metrics and batch serving SHALL NOT train, tune thresholds, read raw test examples, invoke final-test inference or modify the evaluation ledger, registry, checkpoints or frozen reports. Requests SHALL load/reuse the same application-owned model hub rather than initialize models per row.

#### Scenario: Serving preserves frozen evidence
- **WHEN** metrics and batch requests are executed
- **THEN** the ledger and frozen artifact digests remain unchanged and no training or final-test evaluation entry point is invoked
