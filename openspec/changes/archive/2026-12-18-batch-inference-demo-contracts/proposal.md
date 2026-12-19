## Why

T3.1 and the verified single-text service are integrated, but T4.1 still lacks bounded batch inference, a usable CSV workflow and source-backed model metrics. The current API only exposes health/models/single prediction; the web demo cannot validate a CSV end to end.

## What Changes

- Add canonical single/batch prediction routes while preserving existing `/api/predict` clients.
- Add bounded JSON and UTF-8 CSV batch inputs with stable row identities, per-row validation results and prediction parity with the frozen single-text contract.
- Extend the demo with CSV upload, ordered result preview and safe result export.
- Expose recorded model metrics with evaluation/model identities and source digests; report missing or incompatible evidence explicitly.
- Add API and web contract coverage on both Windows and Ubuntu.

## Capabilities

### New Capabilities
- `batch-sentiment-demo`: Bounded JSON/CSV inference, compatible routes and an accessible CSV upload/results/export workflow.
- `registry-metrics-exposure`: Read-only, provenance-bound publication of existing model performance and availability.

### Modified Capabilities

None. Existing inference decisions, calibration semantics, availability and final-test consumption requirements remain authoritative.

## Impact

Affects api schemas/routes and the existing ModelHub, web/index.html, contract tests and deployment documentation. Reuses the current verified registry and local-only loading. No new training, threshold selection, label adjudication, model weights, PDF generation or locked-test evaluation is included. This completes the outstanding API/web portion of T4.1 from the supplied task plan; it is a proposal only.
