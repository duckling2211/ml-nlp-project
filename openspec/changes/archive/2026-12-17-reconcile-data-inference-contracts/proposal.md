## Why

Review of remote PR #6 at `d9ee48b` found eight adjudication entries with incorrect sentence hashes, a serving decision rule that differs from frozen evaluation, and checkpoint detection that accepts empty directories. These defects block reliable integration of the latest data and inference updates into develop.

## What Changes

- Validate every approved adjudication against its own source row and publish explicit training snapshot identities without rewriting historical model provenance.
- Share the frozen neutral-threshold decision rule between evaluation and serving, with explicit class order and probability-space metadata.
- Detect actual complete local model resources and expose deterministic unavailable-model responses when resources are missing.
- Add lightweight regression evidence for the reviewed failures, preserving frozen thresholds and existing locked-test reports.

## Capabilities

### New Capabilities
- `inference-decision-contract`: Consistent frozen decisions, calibration semantics, and local model availability across evaluation and API serving.

### Modified Capabilities
- `classical-sentiment-experiments`: Strengthen source-row adjudication checks and immutable training-snapshot lineage for published models and metrics.

## Impact

Affects adjudication logs and data provenance validation, the shared evaluator and registry metadata, API model loading and prediction, and focused regression tests. PR #6 is still unmerged; implementation must reconcile its latest source with develop before changing the integration target. No new sentiment-label decisions, automatic retraining, threshold tuning, or locked-test evaluation are authorized by this proposal. Commit and push remain manual.
