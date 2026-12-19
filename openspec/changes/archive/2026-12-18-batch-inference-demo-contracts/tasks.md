## 1. Contracts and service structure

- [x] 1.1 Create a task branch from updated develop, confirm registry/API state and capture frozen artifact/ledger digests.
- [x] 1.2 Add explicit request/row-error/batch-response schemas and route aliases while preserving existing single-text response behavior.
- [x] 1.3 Reuse application-owned ModelHub and shared probability/decision response logic; add single-versus-batch parity tests with injected models.

## 2. Bounded JSON and CSV inference

- [x] 2.1 Implement JSON batches of 1–100 records, stable row_index/order, per-row text validation and global unavailable-model HTTP 503 behavior.
- [x] 2.2 Implement bounded UTF-8/BOM CSV ingestion with strict quoting/header validation, 1 MiB/100-row limits and no inference on whole-request rejection.
- [x] 2.3 Add contracts for duplicate/blank/oversized rows, non-ASCII text, quoted commas/newlines, CRLF/LF, duplicate/missing headers, malformed CSV and unsupported encoding.
- [x] 2.4 Default batch explanations off, verify model reuse and document an illustrative small-batch runtime measurement without claiming an SLA.

## 3. Recorded metrics

- [x] 3.1 Add an evidence adapter matching recorded model versions and frozen decisions to configured models, with evaluation identity and source digests.
- [x] 3.2 Implement GET /metrics with separate availability/evidence status and explicit missing/mismatched-evidence reasons; test that unverified candidates never receive fallback scores.
- [x] 3.3 Prove metrics and inference requests do not invoke training/final-test evaluation, read raw test rows, or change registry/report/ledger digests.

## 4. Demo CSV workflow

- [x] 4.1 Add model-aware CSV upload, loading/limit/error states and ordered row previews with literal text rendering.
- [x] 4.2 Add correctly quoted UTF-8 result exports with formula neutralization and documented export-only transformation.
- [x] 4.3 Exercise the actual upload/results/export flow, mixed row errors, empty results, unavailable models and hostile markup/formula fixtures.

## 5. Validation and handoff

- [x] 5.1 Document routes, limits, schemas, metrics evidence, UTF-8 behavior and local model-resource requirements with usable examples.
- [x] 5.2 Run full pytest and Windows/Ubuntu CI, verify frozen digests, and record smoke-test evidence using fixture or manually supplied text only.
- [x] 5.3 Publish a reviewable PR with endpoint contracts and before/after evidence; preserve normal teammate approval and merge requirements.
