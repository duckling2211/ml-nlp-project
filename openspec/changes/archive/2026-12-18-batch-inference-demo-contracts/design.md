## Context

See proposal.md for motivation. Baseline develop is bfe716d after Windows compatibility PR #9 merged with both full CI jobs passing (225 tests per OS). The current app owns a lifespan-initialized ModelHub and exposes /api/health, /api/models and /api/predict. It has no batch/CSV or metrics route. The existing inference-decision-contract main spec remains the authority for labels, calibration, local availability and consumed final-test evaluation. The supplied task plan identifies these missing service/demo pieces as T4.1.

## Goals / Non-Goals

Goals: finish the bounded API/CSV demo flow without changing model decisions or claiming unsupported performance. Preserve old API clients and maintain Windows/Ubuntu compatibility.

Non-goals: model retraining, new calibration, threshold selection, label decisions, final-test inference, job queues, distributed execution, PDF generation or a new frontend framework.

## Decisions

### Reuse a single prediction contract

Add schemas.py and router_inference.py (plus a small metrics router if needed), retaining app construction/lifespan and ModelHub in the current service. Extract a probability-to-response helper only as needed so single and batch use identical decisions/lineage. Aliases call the same handlers. Keep the 1–100 record bound explicit and reject oversized JSON batches before inference. Validate each item independently so one blank item does not silently discard valid rows. Optional explanations default off for batches to bound occlusion cost; single prediction keeps its existing behavior. Reuse loaded models, with batch/vectorized probabilities where supported. Serial row inference is acceptable initially within the small bound if measured and documented; no background-job infrastructure is introduced.

### Parse CSV on the server

Use Python's standard csv parser with strict parsing and utf-8-sig decoding, enforcing a 1 MiB read bound before parsing/inference and rejecting a 101st data record before inference. Exactly one text header is mandatory, extra columns ignored, row_index follows parsed record order. Malformed CSV/encoding/header returns 422, limits return 413, per-row invalid text returns an error record inside a successful batch response. A configured unavailable model returns 503 for the entire request. This avoids browser CSV parsing/CDN dependencies and keeps error semantics consistent across Windows and Unix newline conventions. JSON and CSV call the same validated batch operation.

### Expose historical metrics with explicit evidence mapping

Read registry snapshots and the existing T3.1 metrics report through a validated adapter mapping recorded model IDs and frozen decision rules to configured model versions. Pin the evidence digest in each response and fail closed on mismatch. Serve matching numeric performance fields and evaluation identity only; no endpoint triggers metric regeneration. Availability and evidence status remain separate: an offline PhoBERT checkpoint may still have matching historical metrics. Unverified v2/calibration/OOF/XAI submissions cannot supply default metrics. GET /metrics is a documented JSON model-performance endpoint, not a Prometheus exporter.

### Keep CSV handling visible and safe

Extend the existing static page with an accessible upload/results area, using textContent for all user data. Render loading/errors/limits and disable duplicate submissions. Generate exports with proper CSV quoting and neutralize formula-capable user cells (including leading whitespace before =,+,-,@); document that export-only transformation while retaining original text in JSON. Reuse the selected model/availability controls. Avoid logging or persisting uploaded feedback or files.

## Risks / Trade-offs

- Per-row XAI can be expensive → default batch explanations off, small bounds, reuse models and record an illustrative runtime measurement without making a production SLA claim.
- CSV identity can be confused by quoted newlines → use parsed record indices and cover multiline/CRLF/BOM fixtures.
- Historical metrics may not match every model → explicit unavailable-evidence records rather than guessed identities/scores.
- Optional weights are not in Git → contract tests inject deterministic models and include unavailable-model paths; native CI covers parsers and response contracts on both OSes.

## Migration Plan

Implement on a task branch from updated develop (bfe716d or newer); Windows compatibility PR #9 is merged. Preserve /api/predict and add aliases/new endpoints; no changes to existing registry bundles are required. Add fixtures/tests and update API/demo usage docs. Verify all frozen hashes and the final-test ledger before/after tests. Rollback removes the new endpoints/CSV UI while leaving the existing single-text service intact. This proposal does not implement or publish the feature.
