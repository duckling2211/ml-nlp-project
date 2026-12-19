# Validation record — 2026-12-19

- Baseline: `develop` / PR #13 merged (`fc5d9db`); task branch `feat/T4.4-report-fixes-and-appendix` (PR #14).
- Original rubric PDF (`ml-model_3.pdf`): available and reviewed; six-section rubric and IEEE conference A4 two-column format preserved.
- Local full suite: **================== 279 passed, 1 warning in 65.58s (0:01:05) ==================** (Python 3.14.3, `typst==0.15.2`, `pypdf==7.4.1`).
- PDF build: **7 pages** (`report/model_report.pdf`, sha256 `f107f1d17fc61aa87c8c2a278958e1f107e002028a01bd4f53266ed5813c0380`), zero Typst errors or warnings, zero `??` or replacement glyphs, bundled TeX Gyre Termes 2.004 fonts verified on page 1.
- Fairness & provenance fixes applied:
  - Asymmetric linear Grid Search explicitly disclosed (54 candidates; only LR tuned `class_weight`, SVM fixed to `balanced`); end-to-end vs. equal-budget asymmetry against PhoBERT stated.
  - SVM `tab-summary` corrected (already Platt-calibrated via `CalibratedClassifierCV`; neutral recovery driven by `tau=0.17`); LR vs. SVM Macro-F1 difference marked non-significant.
  - Dev split reuse (`HPO/best_epoch` + `tau` on 1,151 rows / 32 neutrals) and small-sample neutral variance noted.
  - Isolated **Appendix A** integrated via `report/evidence_sources.json` and `src/reporting/evidence.py` (`artifacts/diagnostics_v1_appendix/appendix_v1_summary.json`, sha256 `4e2dd123229cda9a8d2069b4bb7b0fd53a842ff056e947464c6901dcfc070090`): fixed-checkpoint bootstrap/McNemar (scientific notation `p`-values; McNemar→Accuracy vs. bootstrap→Macro-F1), NLL/Brier-first dev calibration (Platt double-calibration noted on SVM), deployed-`tau` selective prediction alongside `argmax`, and matched 3-seed `[42, 100, 2026]` sensitivity audit.
- Excluded from v1.0.0: XAI faithfulness/case studies (`d9ee48b`, missing provenance and no tracked PhoBERT attribution script under `src/`) and `phobert_ens_ls_v2`.
- Frozen preservation: read-only check only; no changes to `locked_test_preds.*`, `test_locked_metrics.json`, `test_evaluation_ledger.json`, `configs/inference.json`, or `models/registry/v1.0.0/*`; no retraining, new test inference, or test-threshold tuning.
- Note: `appendix_v1_summary.json` records `working_tree_dirty: true` because it was generated prior to committing PR #14; all input SHA-256 digests and `script_sha256` are pinned directly inside the JSON and verified by `src/reporting/evidence.py`.

Pending: visual inspection of the rendered Appendix A pages and teammate PR #14 review/merge (plus dedicated follow-up PR for PhoBERT black-box XAI with full provenance).
