# Review evidence

Reviewed current develop a0080d6 and remote PR #6 d9ee48be69f07c6c4a3616a815b202b44d4daecc. PR #7 diagnostics integration at 6d01a73 was considered as integration context; the findings below concern PR #6. No full-repository approval is implied.

## Findings

1. **P1 — Invalid source hashes in eight new adjudications.** `data/adjudication_log.json` assigns the original conflict sentence hash to rows 4960, 7501, 5631, 3432, 1463, 3074, 10204 and 11304. Comparison against original source sentence SHA-256 values shows all eight differ. Existing provenance checks in `src/data/feature_splits.py` reject these entries before experiments. The original row 11417 hash matches. Verify approval and each row's actual hash before materializing a new snapshot; retain historical artifact lineage.
2. **P1 — Serving and frozen evaluation disagree on labels.** `api/main.py:45` returns unrestricted argmax when neutral falls below threshold, while the evaluator chooses between polar classes only. Extracting the actual API function and passing [0.40, 0.45, 0.15] with threshold 0.51 returns neutral (1), whereas the frozen rule returns negative (0). Use a single validated rule and preserve the original threshold probability space.
3. **P2 — Empty checkpoint directories appear available.** `api/main.py:109` applies `any()` to generator objects returned by glob. Each generator is truthy even when it yields no files. Reproducing the expression against an empty temporary directory returns True. Validate actual files and complete resources, then isolate loader failure so an unavailable PhoBERT model does not prevent valid alternatives from starting.

## Verification and limits

- `tests/test_stats_eval.py`: 25 passed on local develop.
- Actual API decision function reproduced the disagreement without initializing models.
- Empty-directory detection reproduced independently without downloading weights.
- No training, threshold selection or locked-test evaluation was run.
- Newly committed calibration/OOF/XAI/selective reports were inspected but not reproduced or certified; corresponding new generator scripts were not included in d9ee48b's diff.
- PR #6 and PR #7 were open at review time; no remote review comment, merge, commit or push was performed.

## Implementation handoff

Implemented locally on `feat/reconcile-data-inference-contracts`, based on reviewed PR #6 head d9ee48b. Full suite: 207 passed; strict OpenSpec validation and diff whitespace checks passed. Twenty-seven frozen artifact digests remain unchanged. Active adjudication log and manifest restored to their approved original bytes; eight new entries retained as a blocked candidate with expected source hashes and approval status. See `docs/reconcile_data_inference_contracts.md` for the before/after evidence table, external-resource requirements and registry migration notes. No commit, push, remote merge, training or locked-test inference was performed.
