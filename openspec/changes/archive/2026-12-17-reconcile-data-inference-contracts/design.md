## Context

See proposal.md for motivation. Develop is at a0080d6 after T2.3. The reviewed remote PR #6 head is d9ee48be69f07c6c4a3616a815b202b44d4daecc; PR #7 diagnostics head is 6d01a73. Both remain open at review time. Existing frozen evaluation and its thresholds are reference behavior, not inputs for new test-driven model selection.

Review evidence is recorded in review.md. The new calibration, OOF, XAI and selective-prediction reports in PR #6 also lack corresponding newly added generator scripts; this review does not certify those reported metrics or the full API.

## Goals / Non-Goals

Goals: repair source identity checks, make deployed labels agree with frozen evaluation, and isolate missing local-model resources so the demo can report availability accurately.

Non-goals: deciding eight new sentiment labels, regenerating locked-test predictions, tuning thresholds, retraining models, implementing additional report generators, or merging/pushing remote branches. The adjudication choices remain subject to human approval; unsupported choices must not be treated as approved by this proposal.

## Decisions

### Validate rows before assigning snapshot identities

Reuse the canonical NFC/SHA-256 procedure and original split/index identities. For each entry verify source text hash, original label and approved decision. Correct hashes only for existing approved decisions; otherwise leave the candidate snapshot blocked with an actionable report. Derive a new snapshot identifier from canonical inputs and adjudication content, recording the parent snapshot and digests. Preserve historical registry/checkpoint/report files and their original provenance. Mutating their metadata to claim the new dataset would falsely imply retraining, so require an explicit new artifact version for later training.

### Reuse the frozen decision rule

Factor the existing validated rule in src/eval/stats_eval.py into an importable lightweight contract and call it from serving. Preserve inclusive neutral comparison and negative-on-polar-tie fallback. Validate dimensions, finite normalized probabilities and threshold range once. Evaluation regression tests must demonstrate unchanged outputs for existing valid inputs.

Registry metadata must state class order, model/training snapshot identity and the probability space in which the threshold was selected. Existing thresholds continue to use original model probabilities. Separately calibrated probabilities serve uncertainty reporting; returned confidence is the calibrated probability for the actual returned label. Never apply a frozen threshold to a new calibrated space implicitly. Legacy registry metadata can receive a documented compatibility mapping only when its original identity is demonstrable; otherwise make that model unavailable with a reason.

### Check concrete local resources and isolate failures

Replace generator-object truthiness with actual file checks. Support the project's single-file checkpoint formats and indexed sharded formats only when all referenced shards exist. Check configuration and local tokenizer/feature assets, then load with local-only behavior. Build the app and model hub through injectable initialization so regression tests can use small fake resources without model downloads or GPU requirements. A failed model load produces unavailable status and a structured HTTP 503 for that model; other valid models remain usable.

A mere directory or filename match is insufficient evidence of a loadable model. Successful loading remains the final availability check.

## Risks / Trade-offs

- New adjudications change training lineage → retain prior frozen artifacts unchanged and mark the candidate snapshot independently; do not imply updated model quality.
- Older registries may lack sufficient metadata → allow only an explicit, verified compatibility mapping and report unsupported entries as unavailable.
- PR heads can change → compare the reviewed hashes with current remote heads before implementation and update evidence instead of silently assuming integration state.
- Optional deep-learning dependencies are absent locally → use focused unit/API tests with injected loaders; report any full-suite dependency blocker separately.

## Migration Plan

1. Recheck remote PR #6/#7 and develop; select the appropriate local integration branch without merging remote PRs automatically.
2. Capture current frozen artifact digests and failing lightweight regression cases.
3. Repair approved data provenance, introduce shared decision semantics and registry compatibility handling, then isolate local loader failures.
4. Run focused data/evaluator/API tests and required pytest where dependencies permit. Publish a before/after evidence table without new locked-test evaluation.
5. Leave commit, push and PR merge to the user. Rollback reverts implementation and candidate snapshot references while preserving historical artifacts.
