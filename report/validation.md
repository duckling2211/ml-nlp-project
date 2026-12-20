# Validation record — 2026-12-19

- Baseline: `develop` / PR #13 merged (`fc5d9db`); task branch `feat/T4.4-report-fixes-and-appendix` (PR #14, code commit `97aa39f`).
- Original rubric PDF (`ml-model_3.pdf`): available and reviewed; six-section rubric and IEEE conference A4 two-column format preserved.
- Local full suite: **279 passed, 1 warning in 59.67s** (Python 3.14.3, `typst==0.15.2`, `pypdf==7.4.1`).
- PDF build: **7 pages** (`report/model_report.pdf`, sha256 `f107f1d17fc61aa87c8c2a278958e1f107e002028a01bd4f53266ed5813c0380`), zero Typst errors or warnings, zero `??` or replacement glyphs, bundled TeX Gyre Termes 2.004 fonts verified on page 1.
- Fairness & provenance fixes applied:
  - Asymmetric linear Grid Search explicitly disclosed (54 candidates; only LR tuned `class_weight`, SVM fixed to `balanced`); end-to-end vs. equal-budget asymmetry against PhoBERT stated.
  - SVM `tab-summary` corrected (already Platt-calibrated via `CalibratedClassifierCV`; neutral recovery driven by `tau=0.17`); LR vs. SVM Macro-F1 difference marked non-significant.
  - Dev split reuse (`HPO/best_epoch` + `tau` on 1,151 rows / 32 neutrals) and small-sample neutral variance noted.
  - Isolated **Appendix A** integrated via `report/evidence_sources.json` and `src/reporting/evidence.py` (`artifacts/diagnostics_v1_appendix/appendix_v1_summary.json`, sha256 `844ecd88e1176623d1feb1fa0334840d504e9b2398cffc41613a5d8e9a925361`): fixed-checkpoint bootstrap/McNemar (scientific notation `p`-values; McNemar→Accuracy vs. bootstrap→Macro-F1), NLL/Brier-first dev calibration (Platt double-calibration noted on SVM), deployed-`tau` selective prediction alongside `argmax`, and matched 3-seed `[42, 100, 2026]` sensitivity audit.
- Excluded from v1.0.0: XAI faithfulness/case studies (`d9ee48b`, missing provenance and no tracked PhoBERT attribution script under `src/`) and `phobert_ens_ls_v2`.
- Frozen preservation: read-only check only; no changes to `locked_test_preds.*`, `test_locked_metrics.json`, `test_evaluation_ledger.json`, `configs/inference.json`, or `models/registry/v1.0.0/*`; no retraining, new test inference, or test-threshold tuning.
- Clean-tree provenance: `appendix_v1_summary.json` was regenerated directly from clean commit `97aa39f` and records `working_tree_dirty: false`; all input SHA-256 digests and `script_sha256` are pinned inside the JSON and verified by `src/reporting/evidence.py`.

Closure — 2026-12-19: PR #13 received APPROVED review (duckling2211, “LGTM”)
and merged as `fc5d9db2c134080e19a50343b6e513e5162d202f`. Ubuntu and Windows
checks passed on the final PR head. Task 4.3 is complete. The merged review
records `ml-model_3.pdf` as available/reviewed with content complete and minor
items deferred (`report/rubric_status.json`); those deferred items remain explicit.
Earlier local test/layout notes above describe their recorded verification run.
No scientific artifact or PDF was changed by spec sync/archive.
