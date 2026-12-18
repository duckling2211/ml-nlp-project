"""T2.3 - Hiệu chỉnh ngưỡng lớp Trung tính, ROC và kiểm định thống kê trên dev.

Đầu vào: một hoặc nhiều file ``.npz`` chứa xác suất dự đoán trên dev.
Định dạng thống nhất (T2.2, T2.3 xuất theo định dạng này):

* ``y_true``         : mảng (n,) nhãn thật, giá trị trong {0, 1, 2}
* ``probs_<tên>``    : mảng (n, 3) xác suất theo thứ tự lớp
                       [0 tiêu cực, 1 trung tính, 2 tích cực]; một file có thể
                       chứa nhiều mô hình (ví dụ ``probs_logreg``, ``probs_linear_svm``)
* ``idx`` (tùy chọn) : số dòng gốc của từng mẫu, dùng để kiểm tra các file
                       cùng thứ tự mẫu

Các bước:

1. ROC One-vs-Rest cho từng lớp và AUC macro.
2. Chọn ngưỡng ``tau_neutral*``: dự đoán Trung tính khi ``P(trung tính) >= tau``,
   ngược lại lấy lớp lớn hơn giữa Tiêu cực và Tích cực. Tìm lưới trên dev để
   tối đa Macro-F1.
3. Khoảng tin cậy 95% bằng bootstrap phân tầng (giữ nguyên số mẫu mỗi lớp).
4. So sánh từng cặp mô hình: bootstrap bắt cặp cho hiệu Macro-F1 và McNemar
   (chính xác) cho tỷ lệ đúng, mức ý nghĩa ``alpha``.

Lưu ý: Macro-F1 sau hiệu chỉnh ngưỡng được đo trên chính dev dùng để chọn
ngưỡng nên lạc quan; con số khách quan là kết quả trên test ở T3.1.

Tham số (lưới tìm tau, số lần bootstrap, mức tin cậy, mức ý nghĩa) đọc từ
``configs/eval.yaml``; seed đọc từ ``configs/base.yaml``. Tham số dòng lệnh, nếu
có, ghi đè cấu hình.

Chạy::

    python -m src.eval.stats_eval artifacts/predictions/linear_dev_probs.npz \
        artifacts/predictions/phobert_dev_probs.npz --out-dir artifacts/eval
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, roc_curve

from src.utils.config import load_config
from src.models.inference_contract import neutral_predictions, validate_probabilities

LABELS = (0, 1, 2)
NEUTRAL = 1
LABEL_NAMES = ("tiêu cực", "trung tính", "tích cực")
DEFAULT_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
EVAL_CONFIG = "configs/eval.yaml"
BASE_CONFIG = "configs/base.yaml"


def load_eval_settings(eval_config: str | Path = EVAL_CONFIG,
                       base_config: str | Path = BASE_CONFIG) -> dict:
    """Đọc tham số T2.3 từ cấu hình chung của nhóm và kiểm tra phần code hỗ trợ."""
    cfg = load_config(eval_config)
    tt, bs = cfg["threshold_tuning"], cfg["bootstrap"]
    if tt.get("target_class", NEUTRAL) != NEUTRAL:
        raise ValueError("Chỉ hỗ trợ hiệu chỉnh ngưỡng cho lớp Trung tính (target_class: 1)")
    if tt.get("optimize_metric", "macro_f1") != "macro_f1":
        raise ValueError("Chỉ hỗ trợ optimize_metric: macro_f1")
    if not bs.get("stratified", True):
        raise ValueError("Chỉ hỗ trợ bootstrap phân tầng (stratified: true)")
    lo, hi, step = tt["search_min"], tt["search_max"], tt["search_step"]
    n_steps = int(round((hi - lo) / step))
    return {
        "grid": np.round(lo + step * np.arange(n_steps + 1), 6),
        "n_boot": int(bs["n_resamples"]),
        "ci_alpha": round(1 - float(bs["confidence_level"]), 10),
        "alpha": float(bs["significance_alpha"]),
        "seed": int(load_config(base_config)["seed"]),
    }


# ------------------------------------------------------------------ đọc dữ liệu

def validate_probs(y_true: np.ndarray, probs: np.ndarray, name: str = "probs") -> None:
    if y_true.ndim != 1 or not np.isin(y_true, LABELS).all():
        raise ValueError("y_true phải là mảng 1 chiều với nhãn trong {0, 1, 2}")
    if probs.shape != (len(y_true), len(LABELS)):
        raise ValueError(f"{name}: cần kích thước ({len(y_true)}, 3), nhận {probs.shape}")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError(f"{name}: xác suất phải nằm trong [0, 1]")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        raise ValueError(f"{name}: tổng xác suất mỗi dòng phải bằng 1")


def load_probs(paths: list[str | Path]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Đọc các file npz; trả về (y_true, {tên mô hình: xác suất})."""
    y_ref = idx_ref = None
    models: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path) as z:
            y = z["y_true"].astype(int)
            idx = z["idx"] if "idx" in z.files else None
            if y_ref is None:
                y_ref, idx_ref = y, idx
            elif not np.array_equal(y, y_ref) or (
                idx is not None and idx_ref is not None and not np.array_equal(idx, idx_ref)
            ):
                raise ValueError(f"{path}: y_true/idx không khớp với file đầu tiên")
            keys = [k for k in z.files if k.startswith("probs_")]
            if not keys:
                raise ValueError(f"{path}: không có mảng probs_<tên>")
            for k in keys:
                name = k[len("probs_"):]
                if name in models:
                    raise ValueError(f"tên mô hình trùng: {name}")
                probs = z[k].astype(float)
                validate_probs(y, probs, k)
                models[name] = probs
    if y_ref is None:
        raise ValueError("cần ít nhất một file xác suất")
    return y_ref, models


# ------------------------------------------------------------------ chỉ số

def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    k = len(LABELS)
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def f1_from_confusion(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)  # 2TP + FP + FN
    return np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_from_confusion(confusion(y_true, y_pred)).mean())


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = confusion(y_true, y_pred)
    f1 = f1_from_confusion(cm)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "f1_per_class": {n: float(v) for n, v in zip(LABEL_NAMES, f1)},
        "confusion_matrix": cm.tolist(),
    }


# ------------------------------------------------------------------ ROC

def roc_ovr(y_true: np.ndarray, probs: np.ndarray, decimals: int = 6) -> dict:
    curves = {}
    for c, name in zip(LABELS, LABEL_NAMES):
        pos = (y_true == c).astype(int)
        fpr, tpr, thr = roc_curve(pos, probs[:, c])
        thr = np.where(np.isinf(thr), 1.0, thr)  # điểm đầu đường cong sklearn là +inf
        curves[name] = {
            "auc": float(roc_auc_score(pos, probs[:, c])),
            "fpr": np.round(fpr, decimals).tolist(),
            "tpr": np.round(tpr, decimals).tolist(),
            "thresholds": np.round(thr, decimals).tolist(),
        }
    return {"macro_auc": float(np.mean([v["auc"] for v in curves.values()])), "classes": curves}


# ------------------------------------------------------------------ ngưỡng

def predict_argmax(probs: np.ndarray) -> np.ndarray:
    return validate_probabilities(probs).argmax(axis=1)


def predict_with_threshold(probs: np.ndarray, tau: float) -> np.ndarray:
    """Trung tính nếu P(trung tính) >= tau; ngược lại lớp lớn hơn giữa 0 và 2."""
    return neutral_predictions(probs, tau)


def tune_neutral_threshold(y_true: np.ndarray, probs: np.ndarray, grid=DEFAULT_GRID) -> dict:
    """Tìm tau tối đa Macro-F1 trên dev.

    Khi nhiều tau cho cùng Macro-F1, chọn tau lớn nhất (ít dự đoán Trung tính
    nhất), để không đổi nhãn khi không có lợi.

    Quy tắc ngưỡng không trùng hẳn với argmax (argmax so P(trung tính) với hai
    lớp kia, không với hằng số), nên ngưỡng tốt nhất có thể kém argmax. Khi đó
    giữ argmax: ``tau_neutral = None`` và ``macro_f1`` là của argmax.
    """
    grid = np.asarray(grid, dtype=float)
    scores = np.array([macro_f1(y_true, predict_with_threshold(probs, t)) for t in grid])
    best = np.flatnonzero(np.isclose(scores, scores.max()))[-1]
    argmax_f1 = macro_f1(y_true, predict_argmax(probs))
    use_threshold = bool(scores[best] > argmax_f1)
    return {
        "tau_neutral": float(grid[best]) if use_threshold else None,
        "macro_f1": float(scores[best]) if use_threshold else argmax_f1,
        "argmax_macro_f1": argmax_f1,
        "best_grid_tau": float(grid[best]),
        "best_grid_macro_f1": float(scores[best]),
        "grid": grid.tolist(),
        "grid_macro_f1": scores.round(6).tolist(),
    }


def predict_tuned(probs: np.ndarray, tau: float | None) -> np.ndarray:
    return predict_argmax(probs) if tau is None else predict_with_threshold(probs, tau)


# ------------------------------------------------------------------ bootstrap

def stratified_bootstrap_indices(y_true: np.ndarray, n_boot: int, seed: int):
    """Sinh n_boot bộ chỉ số; mỗi lớp lấy mẫu có hoàn lại đúng bằng số mẫu của nó."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y_true == c) for c in LABELS]
    groups = [g for g in groups if len(g)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])


def _boot_stats(y_true, y_pred, idx) -> np.ndarray:
    cm = confusion(y_true[idx], y_pred[idx])
    f1 = f1_from_confusion(cm)
    return np.concatenate([[f1.mean(), np.trace(cm) / cm.sum()], f1])


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Khoảng tin cậy phân vị (1 - alpha) cho Macro-F1, accuracy và F1 từng lớp."""
    names = ["macro_f1", "accuracy"] + [f"f1_{n}" for n in LABEL_NAMES]
    point = _boot_stats(y_true, y_pred, np.arange(len(y_true)))
    boots = np.array([_boot_stats(y_true, y_pred, i)
                      for i in stratified_bootstrap_indices(y_true, n_boot, seed)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2], axis=0)
    return {n: {"point": float(p), "low": float(l), "high": float(h)}
            for n, p, l, h in zip(names, point, lo, hi)}


def paired_bootstrap_test(y_true, pred_a, pred_b, n_boot: int = 1000, seed: int = 42,
                          alpha: float = 0.05) -> dict:
    """Kiểm định hai phía H0: Macro-F1(A) = Macro-F1(B), cùng bộ chỉ số cho A và B."""
    diff = macro_f1(y_true, pred_a) - macro_f1(y_true, pred_b)
    boots = np.array([macro_f1(y_true[i], pred_a[i]) - macro_f1(y_true[i], pred_b[i])
                      for i in stratified_bootstrap_indices(y_true, n_boot, seed)])
    if np.all(boots == 0):
        p = 1.0
    else:
        # +1 ở tử và mẫu để p không bao giờ bằng 0 với số lần lặp hữu hạn
        tail = min((boots <= 0).sum(), (boots >= 0).sum())
        p = min(1.0, 2 * (tail + 1) / (n_boot + 1))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"macro_f1_diff": float(diff), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(p), "significant": bool(p < alpha)}


def mcnemar_test(y_true, pred_a, pred_b, alpha: float = 0.05) -> dict:
    """McNemar chính xác trên các mẫu chỉ một trong hai mô hình đoán đúng."""
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b01 = int((a_ok & ~b_ok).sum())  # A đúng, B sai
    b10 = int((~a_ok & b_ok).sum())  # A sai, B đúng
    n = b01 + b10
    p = 1.0 if n == 0 else float(binomtest(b01, n, 0.5).pvalue)
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": p, "significant": bool(p < alpha)}


# ------------------------------------------------------------------ chạy

def decision_rule(tau: float | None) -> dict:
    """Quy tắc quyết định theo schema T3.2 (``decision_rule`` trong metadata dự đoán test)."""
    if tau is None:
        return {"type": "argmax"}
    return {"type": "neutral_threshold", "tau": float(tau)}


def run(prob_paths: list[str | Path], out_dir: str | Path, n_boot: int = 1000,
        seed: int = 42, alpha: float = 0.05, grid=DEFAULT_GRID,
        ci_alpha: float | None = None) -> dict:
    """``alpha``: mức ý nghĩa của kiểm định; ``ci_alpha``: 1 - mức tin cậy (mặc định = alpha)."""
    ci_alpha = alpha if ci_alpha is None else ci_alpha
    y, models = load_probs(prob_paths)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    roc = {name: roc_ovr(y, p) for name, p in models.items()}
    per_model, preds = {}, {}
    for name, p in models.items():
        tuned = tune_neutral_threshold(y, p, grid)
        preds[name] = predict_tuned(p, tuned["tau_neutral"])
        per_model[name] = {
            "macro_auc": roc[name]["macro_auc"],
            "threshold": tuned,
            "argmax": summarize(y, predict_argmax(p)),
            "tuned": summarize(y, preds[name]),
            "bootstrap_ci_tuned": bootstrap_ci(y, preds[name], n_boot, seed, ci_alpha),
        }

    pairwise = []
    for a, b in itertools.combinations(models, 2):
        pairwise.append({
            "model_a": a, "model_b": b,
            "paired_bootstrap_macro_f1": paired_bootstrap_test(y, preds[a], preds[b], n_boot, seed, alpha),
            "mcnemar_accuracy": mcnemar_test(y, preds[a], preds[b], alpha),
        })

    meta = {
        "task": "T2.3",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": [str(p) for p in prob_paths],
        "n_dev": int(len(y)),
        "class_counts": np.bincount(y, minlength=3).tolist(),
        "n_boot": n_boot, "seed": seed, "alpha": alpha, "confidence_level": round(1 - ci_alpha, 10),
        "tau_grid": {"min": float(np.min(grid)), "max": float(np.max(grid)), "n": int(len(grid))},
        "note": "Macro-F1 sau hiệu chỉnh đo trên chính dev dùng để chọn tau nên lạc quan; "
                "kết quả khách quan lấy từ test ở T3.1.",
    }
    report = {**meta, "models": per_model, "pairwise_tests": pairwise}

    with open(out_dir / "dev_roc_curves.json", "w", encoding="utf-8") as f:
        json.dump({**meta, "models": roc}, f, ensure_ascii=False)
    with open(out_dir / "dev_stats_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(out_dir / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump({n: {"tau_neutral": m["threshold"]["tau_neutral"],
                       "decision_rule": decision_rule(m["threshold"]["tau_neutral"])}
                   for n, m in per_model.items()}, f, ensure_ascii=False, indent=2)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T2.3 - ngưỡng tau_neutral, ROC, bootstrap")
    ap.add_argument("probs", nargs="+", help="file .npz xác suất dev")
    ap.add_argument("--out-dir", default="artifacts/eval")
    ap.add_argument("--config", default=EVAL_CONFIG, help="cấu hình đánh giá (mặc định configs/eval.yaml)")
    ap.add_argument("--n-boot", type=int, help="ghi đè bootstrap.n_resamples")
    ap.add_argument("--seed", type=int, help="ghi đè seed trong configs/base.yaml")
    ap.add_argument("--alpha", type=float, help="ghi đè bootstrap.significance_alpha")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_eval_settings(args.config)
    for key in ("n_boot", "seed", "alpha"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    rep = run(args.probs, args.out_dir, cfg["n_boot"], cfg["seed"], cfg["alpha"],
              grid=cfg["grid"], ci_alpha=cfg["ci_alpha"])
    for name, m in rep["models"].items():
        ci = m["bootstrap_ci_tuned"]["macro_f1"]
        tau = m["threshold"]["tau_neutral"]
        tau_s = "argmax" if tau is None else f"{tau:.2f}"
        print(f"{name}: AUC={m['macro_auc']:.4f} | argmax F1={m['threshold']['argmax_macro_f1']:.4f} "
              f"| tau*={tau_s} F1={m['threshold']['macro_f1']:.4f} "
              f"[{ci['low']:.4f}, {ci['high']:.4f}]")
    for t in rep["pairwise_tests"]:
        pb, mc = t["paired_bootstrap_macro_f1"], t["mcnemar_accuracy"]
        print(f"{t['model_a']} vs {t['model_b']}: ΔF1={pb['macro_f1_diff']:+.4f} "
              f"p={pb['p_value']:.4f} | McNemar p={mc['p_value']:.4f}")
    print(f"Đã ghi kết quả vào {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
