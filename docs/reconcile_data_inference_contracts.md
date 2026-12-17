# Reconcile data and inference contracts

## Integration scope

Local branch: `feat/reconcile-data-inference-contracts`, based on remote PR #6 head `d9ee48be69f07c6c4a3616a815b202b44d4daecc` so these changes repair the reviewed code directly. Develop remained `a0080d6`; PR #7 remained `6d01a73`. No PR was merged. Implementation was initially prepared without commit or push; the user subsequently authorized publication and a draft PR. PR #6 was subsequently closed without merging. By user request, PR #8 now integrates that history and its repairs directly into develop; review the complete diff against develop.

## Review evidence

| Case | Before | After |
| --- | --- | --- |
| Eight new adjudications | Copied SHA-256 from row 11417; upstream loader applied them without checking identity | All decisions checked against original NFC sentence, split/index, original label and explicit approval before mutation |
| Candidate training data | Active log and manifest claimed nine applied changes | Original approved log/manifest restored byte-for-byte; submitted nine-entry candidate retained separately, with eight blocked rows and expected hashes in candidate audit |
| Neutral argmax below threshold | API returned neutral for `[0.40, 0.45, 0.15]`, tau `0.51`; evaluator returned negative | Shared decision rule returns negative; inclusive boundary and negative polar ties preserved |
| Empty checkpoint directory | Generator-object truthiness marked weights present | Actual nonempty weights and complete shard indexes checked before any load |
| Failed PhoBERT load | Retried with network access, risking API startup failure | Local-only loading; per-model failure isolation; structured HTTP 503 |
| Calibration semantics | Calibrated values returned without an explicit decision-space identity | Frozen thresholds use original model probabilities; separate decision/uncertainty fields and confidence for returned label |
| Unverified model metadata | v2 metrics/threshold defaults could be advertised without matching lineage | Candidate v2 unavailable until verified model/training/decision metadata is supplied |

The initial lightweight regression checks failed for all three reviewed defects. No new sentiment-label decision was made. The approved row 11417 remains positive (2); row 11293 already has label 2.

## Training lineage

- `data/adjudication_log.json` and `data/processed/splits_manifest.json` match the approved pre-candidate versions in `fd28aee`.
- `data/adjudication_candidates/d9ee48b.json` and its companion split manifest retain the submitted files unchanged.
- `data/processed/training_snapshot.json` identifies the approved snapshot. `candidate_training_snapshot.json` is an unapproved identity preview with a parent identifier and eight validation errors; it is not training input.
- Training snapshot identity hashes the ordered row digest, train source-file digests and adjudication-log digest. Newly published classical runs require that identity and retain the original adjudication digest in provenance.
- Auditing a candidate never promotes it. Correct each hash, record explicit per-decision approval, validate the whole log and produce a new version before later fitting. Existing frozen artifacts retain their original provenance.

Reproduce the candidate audit without reading dev/test examples:

```bash
python -m src.data.training_snapshot
```

## Registry compatibility and serving

`configs/inference.json` is an explicit compatibility mapping for the existing LR, SVM and PhoBERT weighted models. It pins the original training row digest, composite training identity, adjudication digest, model version, class order, frozen T2.3 threshold, original probability space, source-evidence hashes and serialized weight hashes. It does not modify the historical registry bundle.

Linear metadata and fitted checkpoints are external/ignored resources. Copy the exact original files to their configured paths; a different checkpoint must receive a separately verified contract. PhoBERT requires complete weights/config, the pinned local tokenizer cache, pyvi and frozen normalization metadata. The tokenizer wrapper now uses the registry snapshot instead of rereading its mutable `source_config_path`. No online fallback is attempted.

The new calibration report remains historical evidence only: it does not supply sufficient model/snapshot/calibration lineage for serving. Consequently the compatibility contracts use `calibration: null`. To enable calibration, provide an explicit version, positive finite temperature and digest-bound evidence for that exact model. Frozen thresholds still use original probabilities.

Response fields:

- `lineage`: model version, training identity, adjudication digest, class order and decision space.
- `prediction.decision_probabilities`: original model probabilities used for the label.
- `prediction.uncertainty_probabilities`: optional temperature-transformed probabilities.
- `prediction.confidence`: uncertainty probability of the returned label; `confidence_space` and `calibration_version` describe it.
- `prediction.probabilities`: compatibility alias for uncertainty probabilities.

ASGI imports do not load models. `create_app` initializes its injectable hub during lifespan. `/api/models` reports each model's availability and reason; `/api/predict` returns HTTP 503 with `code`, `model_id` and `reason` for a configured unavailable model.

## Validation

Final validation:

- `python -m pytest -q`: **223 passed**, no skips, one upstream Starlette/httpx deprecation warning (14.96 seconds), including the follow-up durable test-lock and web-rendering regressions.
- `python -m compileall -q api src/data src/models src/eval src/experiments`: passed.
- `git diff --check`: passed.
- `openspec validate reconcile-data-inference-contracts --strict`: passed.
- All 27 baseline artifact digests unchanged; active adjudication log and split manifest match their approved original bytes.
- API smoke test using real local LR and SVM on manually supplied text: HTTP 200 for both. Missing local PhoBERT resources: structured HTTP 503; healthy alternatives remain available.
- The initial full-suite collection blocker (missing Torch) was resolved by installing the already-declared dependency in `.venv`. FastAPI/httpx were also installed from the project's declared dependencies; requirements were unchanged.

 No real model training, threshold tuning or locked-test inference is part of this change. Existing unit tests may read raw test data to verify data-pipeline integrity; that is distinct from running locked-test model evaluation.

The baseline digest inventory is `artifacts/audits/reconcile_contracts_frozen_digests.json`. It covers 27 pre-existing registry, report and local linear-checkpoint files. Their contents must remain unchanged. The candidate reports, calibration/OOF/XAI/selective-prediction numbers and prior test results were not regenerated or newly certified.

## Manual handoff

The user authorized commit, push and creation of a draft PR after implementation. PR #8 now targets `develop` and supersedes the closed PR #6, retaining its original history. The user authorized the durable-lock fix, full testing, another review, commit/push and merge if eligible. Normal teammate approval and applicable GitHub branch rules still apply.

Main specs were synced and the completed change was archived to `openspec/changes/archive/2026-12-17-reconcile-data-inference-contracts/`. The repository ignores OpenSpec by default; the two affected main specs and this archive are explicitly included in the publication commit. Other local changes and archives remain ignored.

Promotion of the eight proposed relabels, retraining, a new model version, PR approval and merge are separate actions.

## Follow-up durable lock and integration review

The official evaluator now claims the fixed repository ledger atomically before loading test rows. Successful, failed, interrupted and corrupt reservations all block another run, including with different threshold/output/CWD arguments. Existing canonical test artifacts also block evaluation when the ledger is missing. The historical evaluation was imported as completed without regenerating any result; the CLI has no reset/force switch.

Fifteen guard tests cover lifecycle, argument changes, concurrent reservations, restart, interrupted/corrupt state, receipt publication failure, historical sealing and incomplete model-set rejection. Only synthetic data can exercise a fresh reservation in these tests. A complete report requires all three selected models.

Full integration review also replaced XAI feature HTML interpolation with text nodes; a Node regression executes the real renderer with hostile markup. Existing locked prediction metadata/indices/probabilities/decisions validate for all three models and 2,290 rows; this validation does not call a model or regenerate metrics. The development probability file differs from the earlier develop version only by tiny normalization changes (maximum absolute difference below 5e-10), with identical indices and labels.

`.github/workflows/pytest.yml` adds the repository's previously missing automatic pytest gate on PRs and protected-branch pushes, using Python 3.12, Node 24 and CPU Torch with model downloads disabled. Local tests pass; remote check results and teammate approval must be checked on the final pushed head before merge.
