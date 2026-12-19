"""Provenance-stamped Tier A diagnostics appendix for sealed v1.0.0.

Place at repo root and run: python compute_appendix_v1.py
Strictly read-only on all existing repo artifacts. Writes only to:
  artifacts/diagnostics_v1_appendix/appendix_v1_summary.json

Does NOT run training, model inference, test-threshold tuning, or touch v2.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval import stats_eval  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "diagnostics_v1_appendix"
OUT_PATH = OUT_DIR / "appendix_v1_summary.json"
N_BOOT = 10000
SEED = 42
COVERAGES = [1.0, 0.95, 0.90, 0.85, 0.80]
N_FOLDS_TEMP = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "--no-pager", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "--no-pager", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        )
        return {"git_commit": commit, "working_tree_dirty": dirty}
    except Exception as exc:
        return {"git_commit": None, "working_tree_dirty": None, "error": str(exc)}


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def safe_probs(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) probability matrix, got {p.shape}")
    p = np.clip(p, 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def probs_to_log_probs(p: np.ndarray) -> np.ndarray:
    return np.log(safe_probs(p))


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    z = probs_to_log_probs(probs) / float(T)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = safe_probs(probs)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = safe_probs(probs)
    y_oh = np.zeros_like(p)
    y_oh[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))


def ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    p = safe_probs(probs)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            total += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(total)


def fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Golden-section minimization of NLL over log(T) in [-2.0, 2.5]."""
    logp = probs_to_log_probs(probs)
    y_idx = np.arange(len(y_true))

    def obj(log_t: float) -> float:
        t = math.exp(log_t)
        z = logp / t
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(-np.mean(z[y_idx, y_true] - lse))

    a, b = -2.0, 2.5
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = obj(c), obj(d)
    for _ in range(70):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = obj(d)
    return float(math.exp((a + b) / 2.0))


def stratified_kfolds(y_true: np.ndarray, n_splits: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for cls in sorted(np.unique(y_true).tolist()):
        idx = np.where(y_true == cls)[0].copy()
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % n_splits].append(int(i))
    return [np.array(sorted(f), dtype=np.int64) for f in folds]


def calibration_block(y_true: np.ndarray, probs: np.ndarray, seed: int = SEED) -> dict:
    probs = safe_probs(probs)
    t_full = fit_temperature(y_true, probs)
    p_full = apply_temperature(probs, t_full)

    folds = stratified_kfolds(y_true, N_FOLDS_TEMP, seed)
    p_oof = np.zeros_like(probs)
    t_folds = []
    for k in range(N_FOLDS_TEMP):
        val_idx = folds[k]
        tr_mask = np.ones(len(y_true), dtype=bool)
        tr_mask[val_idx] = False
        tk = fit_temperature(y_true[tr_mask], probs[tr_mask])
        t_folds.append(round(tk, 6))
        p_oof[val_idx] = apply_temperature(probs[val_idx], tk)

    return {
        "n_samples": int(len(y_true)),
        "raw": {
            "nll": round(nll_score(y_true, probs), 6),
            "brier": round(brier_multiclass(y_true, probs), 6),
            "ece_10bins": round(ece_score(y_true, probs, 10), 6),
        },
        "temp_scaled_in_sample": {
            "temperature_T": round(t_full, 6),
            "nll": round(nll_score(y_true, p_full), 6),
            "brier": round(brier_multiclass(y_true, p_full), 6),
            "ece_10bins": round(ece_score(y_true, p_full, 10), 6),
        },
        "temp_scaled_oof_5fold": {
            "fold_temperatures": t_folds,
            "mean_temperature_T": round(float(np.mean(t_folds)), 6),
            "nll": round(nll_score(y_true, p_oof), 6),
            "brier": round(brier_multiclass(y_true, p_oof), 6),
            "ece_10bins": round(ece_score(y_true, p_oof, 10), 6),
        },
        "_oof_probs": p_oof,
    }


def selective_block(y_true: np.ndarray, probs: np.ndarray, decision_fn=None) -> list[dict]:
    p = safe_probs(probs)
    ent = -np.sum(p * np.log(p), axis=1) / math.log(3.0)
    preds = p.argmax(axis=1) if decision_fn is None else decision_fn(p)
    order = np.argsort(ent, kind="mergesort")
    n = len(y_true)
    rows = []
    for cov in COVERAGES:
        k = int(round(cov * n))
        keep = order[:k]
        yk, pk = y_true[keep], preds[keep]
        acc = float((yk == pk).mean())
        mf1 = float(stats_eval.macro_f1(yk, pk))
        cm = stats_eval.confusion(yk, pk)
        f1s = stats_eval.f1_from_confusion(cm)
        rows.append({
            "target_coverage": cov,
            "actual_coverage": round(k / n, 4),
            "entropy_norm_cutoff": round(float(ent[keep[-1]]), 4),
            "retained": k,
            "abstained": n - k,
            "neutral_retained": int((yk == 1).sum()),
            "neutral_total": int((y_true == 1).sum()),
            "accuracy": round(acc, 6),
            "macro_f1": round(mf1, 6),
            "neutral_f1": round(float(f1s[1]), 6),
        })
    return rows


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = float(running)
    return adj


def format_p_parts(p: float) -> dict:
    if p <= 0.0:
        return {"text": "0", "mantissa": "0", "exponent": None}
    if p < 1e-3:
        exp = math.floor(math.log10(p))
        mant = p / (10.0 ** exp)
        if round(mant, 2) >= 10.0:
            mant /= 10.0
            exp += 1
        return {"text": f"{mant:.2f}e{exp}", "mantissa": f"{mant:.2f}", "exponent": int(exp)}
    return {"text": f"{p:.4f}", "mantissa": f"{p:.4f}", "exponent": None}


def pick_key(keys: list[str], candidates: list[str]) -> str | None:
    for c in candidates:
        if c in keys:
            return c
    return None


def audit_sensitivity(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    summary_rep = data["tier1_seed_stability"]["summary"]
    checks = {}
    for group_key, prefix in [("weighted_runs", "weighted"), ("ce_runs", "ce")]:
        runs = data["tier1_seed_stability"][group_key]
        acc = np.array([r["dev_accuracy"] for r in runs], dtype=np.float64)
        mf1 = np.array([r["dev_macro_f1"] for r in runs], dtype=np.float64)
        nf1 = np.array([r["dev_neu_f1"] for r in runs], dtype=np.float64)
        checks[prefix] = {
            "n_seeds": len(runs),
            "seeds": [r["seed"] for r in runs],
            "accuracy_mean": round(float(acc.mean()), 6),
            "accuracy_std_ddof1": round(float(acc.std(ddof=1)), 6),
            "macro_f1_mean": round(float(mf1.mean()), 6),
            "macro_f1_std_ddof1": round(float(mf1.std(ddof=1)), 6),
            "macro_f1_min": round(float(mf1.min()), 6),
            "macro_f1_max": round(float(mf1.max()), 6),
            "neu_f1_mean": round(float(nf1.mean()), 6),
            "neu_f1_std_ddof1": round(float(nf1.std(ddof=1)), 6),
            "neu_f1_min": round(float(nf1.min()), 6),
            "neu_f1_max": round(float(nf1.max()), 6),
            "matches_file_summary": (
                abs(mf1.mean() - summary_rep[f"{prefix}_macro_f1_mean"]) < 1e-5
                and abs(mf1.std(ddof=1) - summary_rep[f"{prefix}_macro_f1_std"]) < 1e-5
                and abs(nf1.mean() - summary_rep[f"{prefix}_neu_f1_mean"]) < 1e-5
                and abs(nf1.std(ddof=1) - summary_rep[f"{prefix}_neu_f1_std"]) < 1e-5
            ),
        }

    acc_ok = True
    rec_ok = True
    prec_ok = True
    max_f1_err = 0.0
    all_runs = (
        data["tier1_seed_stability"]["weighted_runs"]
        + data["tier1_seed_stability"]["ce_runs"]
        + data["tier1_optimizer_sensitivity"]
        + [r for r in data["tier2_preprocessing_and_length"] if "dev_accuracy" in r]
    )
    for r in all_runs:
        if abs(r["dev_accuracy"] * 1151 - round(r["dev_accuracy"] * 1151)) > 0.01:
            acc_ok = False
        tp = r["dev_neu_recall"] * 32
        if abs(tp - round(tp)) > 0.01:
            rec_ok = False
        p, rec = r["dev_neu_precision"], r["dev_neu_recall"]
        if p > 0 and abs((round(tp) / p) - round(round(tp) / p)) > 0.01:
            prec_ok = False
        f1_calc = 2 * p * rec / (p + rec)
        max_f1_err = max(max_f1_err, abs(f1_calc - r["dev_neu_f1"]))

    return {
        "source_file": "artifacts/experiments/phobert_sensitivity.json",
        "source_sha256": sha256_file(path),
        "provenance_note": (
            "Committed in 5e342c7 (2026-12-09); no tracked generator script in repo; "
            "base_config and seed=42 match v1.0.0."
        ),
        "seed_stability": checks,
        "optimizer_sensitivity": data["tier1_optimizer_sensitivity"],
        "length_and_preprocessing": data["tier2_preprocessing_and_length"],
        "integrity_checks": {
            "all_dev_accuracy_exact_counts_of_1151": acc_ok,
            "all_dev_neutral_recall_exact_counts_of_32": rec_ok,
            "all_dev_neutral_pred_counts_exact_integers": prec_ok,
            "max_neutral_f1_recompute_diff": round(max_f1_err, 6),
        },
    }


def extract_pvalue(res: dict, prefer_key: str = "macro_f1") -> float | None:
    for k in ("p_value", "p_value_two_sided", "p_two_sided", "pvalue", "p"):
        if k in res and isinstance(res[k], (int, float)):
            return float(res[k])
    if prefer_key in res and isinstance(res[prefer_key], dict):
        return extract_pvalue(res[prefer_key], prefer_key)
    return None


def main() -> None:
    paths = {
        "locked_test_npz": ROOT / "artifacts/predictions/locked_test_preds.npz",
        "locked_test_meta": ROOT / "artifacts/predictions/locked_test_preds.meta.json",
        "locked_metrics": ROOT / "artifacts/eval/test_locked_metrics.json",
        "linear_dev_npz": ROOT / "artifacts/predictions/linear_dev_probs.npz",
        "linear_dev_meta": ROOT / "artifacts/predictions/linear_dev_probs.meta.json",
        "phobert_dev_npz": ROOT / "artifacts/predictions/phobert_dev_probs.npz",
        "phobert_dev_meta": ROOT / "artifacts/predictions/phobert_dev_probs.meta.json",
        "phobert_sensitivity": ROOT / "artifacts/experiments/phobert_sensitivity.json",
    }
    for name, p in paths.items():
        if not p.exists():
            sys.exit(f"Missing required input: {name} -> {p}")

    test_npz = np.load(paths["locked_test_npz"], allow_pickle=False)
    lin_npz = np.load(paths["linear_dev_npz"], allow_pickle=False)
    pb_npz = np.load(paths["phobert_dev_npz"], allow_pickle=False)
    print("locked_test_preds.npz keys:", {k: test_npz[k].shape for k in test_npz.files})
    print("linear_dev_probs.npz keys: ", {k: lin_npz[k].shape for k in lin_npz.files})
    print("phobert_dev_probs.npz keys:", {k: pb_npz[k].shape for k in pb_npz.files})

    y_key = pick_key(test_npz.files, ["y_true", "labels", "y"])
    if y_key is None:
        sys.exit(f"Could not find y_true in locked_test_preds.npz keys: {test_npz.files}")
    y_test = test_npz[y_key].astype(np.int64)
    if len(y_test) != 2290:
        sys.exit(f"Unexpected test length: {len(y_test)} (expected 2290)")

    # Explicit mapping for locked_test_preds.npz schema:
    # preds_logreg, preds_linear_svm, preds_phobert + probs_* (2290, 3)
    test_models = {}
    for canonical, k in [
        ("logreg_tuned", "preds_logreg"),
        ("linear_svm_tuned", "preds_linear_svm"),
        ("phobert_weighted_tuned", "preds_phobert"),
    ]:
        if k in test_npz.files:
            test_models[canonical] = (k, np.asarray(test_npz[k], dtype=np.int64))
    for canonical, pk in [
        ("logreg_argmax", "probs_logreg"),
        ("linear_svm_argmax", "probs_linear_svm"),
        ("phobert_weighted_argmax", "probs_phobert"),
    ]:
        if pk in test_npz.files:
            test_models[canonical] = (
                f"{pk}.argmax(1)",
                np.asarray(test_npz[pk]).argmax(axis=1).astype(np.int64),
            )

    if not {"logreg_tuned", "linear_svm_tuned", "phobert_weighted_tuned"}.issubset(test_models):
        sys.exit(
            f"Could not auto-map all 3 tuned test models. Found: {list(test_models.keys())} "
            f"from keys {test_npz.files}. Paste those keys back so we map them explicitly."
        )

    point_summary = {}
    for m, (src_key, yp) in test_models.items():
        s = stats_eval.summarize(y_test, yp)
        cm = stats_eval.confusion(y_test, yp)
        f1s = stats_eval.f1_from_confusion(cm)
        sup = cm.sum(axis=1)
        acc = float(np.trace(cm) / cm.sum())
        mf1 = float(np.mean(f1s))
        wf1 = float(np.sum(f1s * sup) / np.sum(sup))
        point_summary[m] = {
            "npz_key": src_key,
            "accuracy": round(acc, 6),
            "macro_f1": round(mf1, 6),
            "weighted_f1": round(wf1, 6),
            "per_class_f1": [round(float(x), 6) for x in f1s],
            "raw_summarize": to_jsonable(s),
        }
    for base in ("logreg", "linear_svm", "phobert_weighted"):
        tk, ak = f"{base}_tuned", f"{base}_argmax"
        if tk in test_models and ak in test_models:
            diffs = int(np.sum(test_models[tk][1] != test_models[ak][1]))
            print(f"Check {tk} vs {ak}: {diffs} differing predictions out of {len(y_test)}")
    print("locked_test_preds.meta.json:", paths["locked_test_meta"].read_text(encoding="utf-8").strip())
    print("Test point checks:", json.dumps(point_summary, indent=2))
    print("paired_bootstrap_test sig:", inspect.signature(stats_eval.paired_bootstrap_test))
    print("bootstrap_ci sig:", inspect.signature(stats_eval.bootstrap_ci))

    boot_cis = {}
    for m, (_, yp) in test_models.items():
        boot_cis[m] = to_jsonable(
            stats_eval.bootstrap_ci(y_test, yp, n_boot=N_BOOT, seed=SEED, alpha=0.05)
        )

    pairs = [
        ("phobert_weighted_tuned", "logreg_tuned"),
        ("phobert_weighted_tuned", "linear_svm_tuned"),
        ("logreg_tuned", "linear_svm_tuned"),
    ]
    pairwise_out = []
    boot_pvals = []
    mcn_pvals = []
    for a, b in pairs:
        pa, pb = test_models[a][1], test_models[b][1]
        pb_res = to_jsonable(
            stats_eval.paired_bootstrap_test(y_test, pa, pb, n_boot=N_BOOT, seed=SEED)
        )
        mc_res = to_jsonable(stats_eval.mcnemar_test(y_test, pa, pb, alpha=0.05))
        pv_b = extract_pvalue(pb_res)
        pv_m = extract_pvalue(mc_res)
        if pv_b is None:
            print(f"WARNING: bootstrap p-value key not detected for {a} vs {b}: {pb_res}")
        if pv_m is None:
            print(f"WARNING: mcnemar p-value key not detected for {a} vs {b}: {mc_res}")
        boot_pvals.append(pv_b)
        mcn_pvals.append(pv_m)
        pairwise_out.append({
            "model_a": a,
            "model_b": b,
            "delta_macro_f1": round(
                stats_eval.macro_f1(y_test, pa) - stats_eval.macro_f1(y_test, pb), 6
            ),
            "paired_bootstrap": pb_res,
            "mcnemar": mc_res,
        })
    adj_b = (
        holm_bonferroni(boot_pvals)
        if all(v is not None for v in boot_pvals)
        else [None] * len(boot_pvals)
    )
    adj_m = (
        holm_bonferroni(mcn_pvals)
        if all(v is not None for v in mcn_pvals)
        else [None] * len(mcn_pvals)
    )
    for row, ab, am in zip(pairwise_out, adj_b, adj_m):
        row["holm_bonferroni_paired_bootstrap_p"] = ab
        row["holm_bonferroni_mcnemar_p"] = am
        row["holm_bonferroni_paired_bootstrap_p_display"] = None if ab is None else format_p_parts(ab)
        row["holm_bonferroni_mcnemar_p_display"] = None if am is None else format_p_parts(am)

    yl_key = pick_key(lin_npz.files, ["y_true", "labels", "y"])
    if yl_key is None:
        sys.exit(f"Could not find y_true in linear_dev_probs.npz keys: {lin_npz.files}")
    y_dev_lin = lin_npz[yl_key].astype(np.int64)
    y_dev_pb = pb_npz["y_true"].astype(np.int64)
    if len(y_dev_lin) != 1151 or len(y_dev_pb) != 1151 or not np.array_equal(y_dev_lin, y_dev_pb):
        sys.exit(
            f"Dev label mismatch: len_lin={len(y_dev_lin)}, len_pb={len(y_dev_pb)}, "
            f"equal={np.array_equal(y_dev_lin, y_dev_pb)}"
        )

    lr_key = pick_key(lin_npz.files, ["probs_logreg", "logreg"])
    svm_key = pick_key(lin_npz.files, ["probs_linear_svm", "linear_svm"])
    if lr_key is None or svm_key is None:
        sys.exit(f"Could not auto-map linear dev probs from {lin_npz.files}.")

    dev_models = {
        "logreg": lin_npz[lr_key],
        "linear_svm": lin_npz[svm_key],
        "phobert_weighted": pb_npz["probs_phobert_weighted"],
        "phobert_ce": pb_npz["probs_phobert_ce"],
    }

    inference_cfg_path = ROOT / "configs/inference.json"
    inference_cfg = json.loads(inference_cfg_path.read_text(encoding="utf-8"))

    calibration = {}
    selective = {}
    for name, probs in dev_models.items():
        cblk = calibration_block(y_dev_lin, probs, seed=SEED)
        p_oof = cblk.pop("_oof_probs")
        calibration[name] = cblk
        entry = {
            "raw_argmax": selective_block(y_dev_lin, probs),
            "oof_temp_scaled_argmax": selective_block(y_dev_lin, p_oof),
        }
        if name in inference_cfg.get("models", {}) and "tau_neutral" in inference_cfg["models"][name]:
            tau = float(inference_cfg["models"][name]["tau_neutral"])
            entry["deployed_tau"] = tau
            entry["raw_tau"] = selective_block(
                y_dev_lin, probs,
                decision_fn=lambda p, t=tau: stats_eval.predict_with_threshold(p, t),
            )
            entry["oof_temp_scaled_tau"] = selective_block(
                y_dev_lin, p_oof,
                decision_fn=lambda p, t=tau: stats_eval.predict_with_threshold(p, t),
            )
        selective[name] = entry

    sens_audit = audit_sensitivity(paths["phobert_sensitivity"])
    sens_raw = json.loads(paths["phobert_sensitivity"].read_text(encoding="utf-8"))
    t1_w = {r["seed"]: r for r in sens_raw["tier1_seed_stability"]["weighted_runs"]}
    t1_c = {r["seed"]: r for r in sens_raw["tier1_seed_stability"]["ce_runs"]}
    shared_seeds = sorted(set(t1_w).intersection(t1_c))
    w_all_mf1 = [r["dev_macro_f1"] for r in t1_w.values()]
    c_all_mf1 = [r["dev_macro_f1"] for r in t1_c.values()]
    def _ms(xs):
        m = sum(xs) / len(xs)
        sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
        return {"mean": round(m, 6), "std": round(sd, 6)}
    w_all_ms, c_all_ms = _ms(w_all_mf1), _ms(c_all_mf1)
    w_shared_mf1 = [t1_w[s]["dev_macro_f1"] for s in shared_seeds]
    c_shared_mf1 = [t1_c[s]["dev_macro_f1"] for s in shared_seeds]
    d_shared_mf1 = [t1_w[s]["dev_macro_f1"] - t1_c[s]["dev_macro_f1"] for s in shared_seeds]
    w_shared_neu = [t1_w[s]["dev_neu_f1"] for s in shared_seeds]
    c_shared_neu = [t1_c[s]["dev_neu_f1"] for s in shared_seeds]
    d_shared_neu = [t1_w[s]["dev_neu_f1"] - t1_c[s]["dev_neu_f1"] for s in shared_seeds]
    base_s42 = t1_w[42]["dev_macro_f1"]
    opt_deltas = []
    for r in sens_raw["tier1_optimizer_sensitivity"]:
        if r["run_id"] == "weighted_lr2e-5_bs32_wu0.1":
            continue
        opt_deltas.append({
            "run_id": r["run_id"], "group": "optimizer",
            "dev_macro_f1": r["dev_macro_f1"], "dev_neu_f1": r["dev_neu_f1"],
            "delta_vs_seed42": round(r["dev_macro_f1"] - base_s42, 6),
            "delta_in_5seed_sd": round((r["dev_macro_f1"] - base_s42) / w_all_ms["std"], 2),
        })
    for r in sens_raw["tier2_preprocessing_and_length"]:
        if "skipped_reason" in r or r["run_id"] == "weighted_len48_pyvi_keep":
            continue
        opt_deltas.append({
            "run_id": r["run_id"], "group": "length",
            "dev_macro_f1": r["dev_macro_f1"], "dev_neu_f1": r["dev_neu_f1"],
            "delta_vs_seed42": round(r["dev_macro_f1"] - base_s42, 6),
            "delta_in_5seed_sd": round((r["dev_macro_f1"] - base_s42) / w_all_ms["std"], 2),
        })
    sens_audit["matched_seed_comparison"] = {
        "shared_seeds": shared_seeds,
        "weighted_macro_f1": _ms(w_shared_mf1), "ce_macro_f1": _ms(c_shared_mf1),
        "diff_macro_f1": _ms(d_shared_mf1),
        "weighted_neu_f1": _ms(w_shared_neu), "ce_neu_f1": _ms(c_shared_neu),
        "diff_neu_f1": _ms(d_shared_neu),
        "weighted_wins_all_shared_seeds": all(d > 0 for d in d_shared_mf1) and all(d > 0 for d in d_shared_neu),
        "weighted_5seed_spread": round(max(w_all_mf1) - min(w_all_mf1), 6),
        "weighted_5seed_std": w_all_ms["std"],
        "seed42_z_weighted_5seed": round((t1_w[42]["dev_macro_f1"] - w_all_ms["mean"]) / w_all_ms["std"], 2),
        "seed42_z_ce_3seed": round((t1_c[42]["dev_macro_f1"] - c_all_ms["mean"]) / c_all_ms["std"], 2),
    }
    sens_audit["single_seed_exploratory_deltas"] = opt_deltas
    sens_audit["tier2_skipped"] = [
        {"run_id": r["run_id"], "skipped_reason": r["skipped_reason"]}
        for r in sens_raw["tier2_preprocessing_and_length"] if "skipped_reason" in r
    ]

    result = {
        "schema_version": 1,
        "scope": (
            "v1.0.0 post-hoc Tier A diagnostics appendix "
            "(strictly read-only; excludes phobert_ens_ls_v2)"
        ),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            **git_info(),
        },
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "parameters": {
            "n_boot": N_BOOT,
            "seed": SEED,
            "n_folds_temp_scaling": N_FOLDS_TEMP,
            "ece_bins": 10,
            "selective_coverages": COVERAGES,
        },
        "inputs_sha256": {
            **{p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths.values()},
            "configs/inference.json": sha256_file(inference_cfg_path),
        },
        "locked_test_bootstrap": {
            "n_samples": int(len(y_test)),
            "point_checks": point_summary,
            "bootstrap_ci95": boot_cis,
            "pairwise_tests": pairwise_out,
        },
        "dev_calibration": calibration,
        "dev_selective_prediction": selective,
        "phobert_sensitivity_audit": sens_audit,
        "limitations": [
            (
                "Dev calibration and selective prediction use the 1,151-row dev split "
                "(only 32 neutral rows, ~6-7 per OOF fold), reused for HPO/best_epoch and tau "
                "selection. Prefer proper scoring rules (NLL, Brier) over equal-width 10-bin ECE."
            ),
            (
                "Temperature scaling fits on log(probs) clipped at 1e-12 rather than raw logits. "
                "linear_svm is already internally Platt-calibrated (CalibratedClassifierCV sigmoid), "
                "making dev T a second calibration stage; phobert_weighted class weights "
                "[0.9360, 14.6344, 0.5367] (27.27x neu/pos) intentionally skew posteriors."
            ),
            (
                "Selective prediction includes both argmax and deployed tau rules; never compare "
                "raw entropy cutoffs across models, and note 2 neutral rows swing F1 sharply at "
                "80% coverage."
            ),
            (
                "Locked test bootstrap (B=10,000, seed 42) uses saved prediction arrays only and "
                "measures test-set sampling variance for fixed checkpoints (not seed/training/split "
                "variance). Exact McNemar tests overall accuracy/error-rate symmetry (96.77% "
                "neg/pos on test), not Macro-F1."
            ),
            (
                "phobert_sensitivity.json (commit 5e342c7) lacks a tracked generator script; "
                "arithmetic checks pass, weighted (5 seeds) vs. CE (3 seeds) is unbalanced overall "
                "(matched 3-seed [42, 100, 2026] comparison added), seed=42 sits above both means, "
                "and single-seed HPO/length scans are non-monotonic and comparable to seed spread."
            ),
            (
                "XAI faithfulness/case studies (d9ee48b) are excluded because their JSONs lack "
                "model/split/method provenance and no PhoBERT attribution script is tracked in "
                "src/ (src/explain/attributor.py covers linear/calibrated-SVM fold margins only)."
            ),
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(to_jsonable(result), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {OUT_PATH.relative_to(ROOT).as_posix()} ({OUT_PATH.stat().st_size} bytes)")
    print("Done! Summary preview:")
    for k in ("logreg", "linear_svm", "phobert_weighted"):
        c = calibration[k]
        print(
            f"  CAL {k:17s}: raw NLL={c['raw']['nll']:.4f} ECE={c['raw']['ece_10bins']:.4f} | "
            f"OOF T={c['temp_scaled_oof_5fold']['mean_temperature_T']:.4f} "
            f"NLL={c['temp_scaled_oof_5fold']['nll']:.4f} "
            f"ECE={c['temp_scaled_oof_5fold']['ece_10bins']:.4f}"
        )
    for r in pairwise_out:
        pb_str = r["holm_bonferroni_paired_bootstrap_p_display"]["text"]
        mc_str = r["holm_bonferroni_mcnemar_p_display"]["text"]
        print(
            f"  PAIR {r['model_a']} vs {r['model_b']}: "
            f"dF1={r['delta_macro_f1']:+.4f}, "
            f"holm_boot_p={pb_str}, holm_mcn_p={mc_str}"
        )
    print("  SENS integrity:", sens_audit["integrity_checks"])


if __name__ == "__main__":
    main()
