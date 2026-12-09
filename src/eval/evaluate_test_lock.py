from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from copy import deepcopy
import os
import tempfile
import yaml
from src.data.dataset import load_lecturer_splits, resolve_split_paths
from src.data.leakage_guard import sha256_file
from src.utils.config import load_config, resolve_path

LABEL_NAMES_EN = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_NAMES_VI = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}


class TestLockError(RuntimeError):
    """Raised when locked test evaluation is invoked without explicit unlock confirmation."""

    __test__ = False


def _git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_test_split_strict(
    confirm_test_lock: bool,
    config_path: str = "configs/base.yaml",
    adjudication_log: str = "data/adjudication_log.json",
    manifest_path: str = "data/processed/splits_manifest.json",
) -> pd.DataFrame:
    """Load the locked test split only when confirm_test_lock=True, verifying manifest hashes."""
    if not confirm_test_lock:
        raise TestLockError(
            "Refusing to access data/test without --confirm-test-lock. "
            "Ensure T2.2 and T2.3 are frozen before running the single-pass test evaluation."
        )

    config = deepcopy(load_config(config_path))
    config["data"]["splits"] = ["train", "dev", "test"]
    manifest = json.loads(resolve_path(manifest_path).read_text(encoding="utf-8"))
    data_dir = resolve_path(config["data"]["raw_dir"])

    hashes = {fp.name: sha256_file(fp) for fp in resolve_split_paths(data_dir, "test")}
    if hashes != manifest.get("raw_file_sha256", {}).get("test"):
        raise ValueError("Stale manifest: source hashes differ for test split")

    handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", encoding="utf-8", delete=False)
    tmp_cfg = handle.name
    try:
        yaml.safe_dump(config, handle)
        handle.close()
        frames = load_lecturer_splits(
            tmp_cfg, adjudication_log=resolve_path(adjudication_log), write_manifest=False
        )
    finally:
        if not handle.closed:
            handle.close()
        if os.path.exists(tmp_cfg):
            os.unlink(tmp_cfg)

    test_df = frames["test"]
    expected_rows = manifest.get("final_lecturer_counts", {}).get("test")
    if expected_rows is not None and len(test_df) != expected_rows:
        raise ValueError(f"Stale manifest: expected {expected_rows} test rows, got {len(test_df)}")
    if test_df["idx"].duplicated().any() or not test_df["sentiment"].isin([0, 1, 2]).all():
        raise ValueError("Invalid row identities or labels in test split")

    required_cols = {"idx", "sent", "sentiment"}
    missing = required_cols - set(test_df.columns)
    if missing:
        raise ValueError(f"Test split missing required columns: {sorted(missing)}")
    return test_df.reset_index(drop=True)


def find_t23_threshold_json(explicit_path: Path | None = None) -> Path:
    """Locate T2.3 threshold JSON either from explicit CLI path or standard artifact folders."""
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Threshold file not found: {explicit_path}")
        return explicit_path

    default_thr = Path("artifacts/eval/thresholds.json")
    if default_thr.is_file():
        return default_thr
    candidates = sorted(Path("artifacts").rglob("*threshold*.json")) + sorted(
        Path("artifacts").rglob("*t23*.json")
    )
    if not candidates:
        raise FileNotFoundError(
            "Could not auto-detect T2.3 threshold JSON under artifacts/. "
            "Pass --thresholds-json explicitly."
        )
    return candidates[0]


def resolve_thresholds(thresholds_path: Path) -> dict[str, Any]:
    """Normalize T2.3 threshold JSON into a standard decision rule dictionary."""
    raw = json.loads(thresholds_path.read_text(encoding="utf-8"))

    # Case 1: explicit neutral threshold scalar
    for key in ("tau_neutral", "tau_neutral_star", "best_threshold", "threshold", "optimal_threshold"):
        if key in raw and isinstance(raw[key], (int, float)):
            return {
                "mode": "neutral_threshold",
                "tau_neutral": float(raw[key]),
                "source_file": thresholds_path.as_posix(),
                "raw": raw,
            }

    # Nested dict lookup (e.g., raw["best"]["tau_neutral"] or raw["weighted"]["tau_neutral"])
    for container_key in ("weighted", "phobert_weighted", "best", "selected", "optimal"):
        sub = raw.get(container_key)
        if isinstance(sub, dict):
            for key in ("tau_neutral", "tau_neutral_star", "best_threshold", "threshold"):
                if key in sub and isinstance(sub[key], (int, float)):
                    return {
                        "mode": "neutral_threshold",
                        "tau_neutral": float(sub[key]),
                        "source_file": thresholds_path.as_posix(),
                        "raw": raw,
                    }

    # Case 2: 3-class multipliers or per-class thresholds
    for key in ("class_multipliers", "multipliers"):
        if key in raw and isinstance(raw[key], list) and len(raw[key]) == 3:
            return {
                "mode": "class_multipliers",
                "multipliers": [float(x) for x in raw[key]],
                "source_file": thresholds_path.as_posix(),
                "raw": raw,
            }

    raise ValueError(
        f"Unrecognized T2.3 threshold schema in {thresholds_path}. "
        f"Top-level keys: {sorted(raw.keys())}"
    )


def apply_decision_rule(probs: np.ndarray, threshold_cfg: dict[str, Any]) -> np.ndarray:
    """Convert (N, 3) class probabilities into discrete predictions {0, 1, 2}."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"Expected probs shape (N, 3), got {probs.shape}")

    mode = threshold_cfg.get("mode", "argmax")
    if mode == "argmax":
        return np.argmax(probs, axis=1).astype(np.int64)

    if mode == "neutral_threshold":
        tau = float(threshold_cfg["tau_neutral"])
        neu_mask = probs[:, 1] >= tau
        non_neu_pred = np.where(probs[:, 0] >= probs[:, 2], 0, 2)
        return np.where(neu_mask, 1, non_neu_pred).astype(np.int64)

    if mode == "class_multipliers":
        mult = np.asarray(threshold_cfg["multipliers"], dtype=np.float64)
        return np.argmax(probs * mult[None, :], axis=1).astype(np.int64)

    raise ValueError(f"Unsupported decision rule mode: {mode}")


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute overall Accuracy, Macro-F1, Weighted-F1, per-class P/R/F1, and 3x3 confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    per_class: dict[str, Any] = {}
    for cls_id in (0, 1, 2):
        per_class[LABEL_NAMES_EN[cls_id]] = {
            "label_id": cls_id,
            "label_vi": LABEL_NAMES_VI[cls_id],
            "precision": round(float(prec[cls_id]), 6),
            "recall": round(float(rec[cls_id]), 6),
            "f1": round(float(f1[cls_id]), 6),
            "support": int(sup[cls_id]),
        }

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def mcnemar_comparison(
    y_true: np.ndarray, pred_baseline: np.ndarray, pred_candidate: np.ndarray
) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing two classifiers on identical test rows."""
    correct_a = np.asarray(pred_baseline) == np.asarray(y_true)
    correct_b = np.asarray(pred_candidate) == np.asarray(y_true)
    n01 = int(np.sum((~correct_a) & correct_b))  # A wrong, B right
    n10 = int(np.sum(correct_a & (~correct_b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        try:
            from scipy.stats import binomtest

            p_val = float(binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        except Exception:
            k = min(n01, n10)
            tail = sum(math.comb(n_disc, i) for i in range(0, k + 1)) / (2**n_disc)
            p_val = float(min(1.0, 2.0 * tail))

    return {
        "baseline_wrong_candidate_right": n01,
        "baseline_right_candidate_wrong": n10,
        "discordant_pairs": n_disc,
        "exact_two_sided_p_value": round(p_val, 6),
    }


def predict_phobert_probs(
    texts: list[str],
    ckpt_dir: Path,
    config_path: Path = Path("configs/phobert.yaml"),
    batch_size: int = 64,
) -> np.ndarray:
    """Run deterministic inference with the frozen PhoBERT checkpoint."""
    import torch
    from transformers import AutoModelForSequenceClassification

    from src.features.phobert_tokenizer import PhoBERTTokenizer

    if not ckpt_dir.is_dir():
        raise FileNotFoundError(
            f"PhoBERT checkpoint directory not found: {ckpt_dir}. "
            "Download phobert_weighted from Google Drive or pass --ckpt-dir."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = PhoBERTTokenizer.from_config(str(config_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir))
    model.to(device)
    model.eval()

    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer.encode_batch(batch_texts, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)
            all_probs.append(probs)

    return np.vstack(all_probs)


def try_load_linear_test_probs(
    test_df: pd.DataFrame,
    linear_model_path: Path | None = None,
    linear_test_npz: Path | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """Optionally load or compute T2.1 linear baseline test probabilities if artifact is present."""
    if linear_test_npz is not None and linear_test_npz.is_file():
        npz = np.load(linear_test_npz)
        if "idx" in npz.files and not np.array_equal(npz["idx"], test_df["idx"].to_numpy()):
            raise ValueError("idx mismatch in --linear-test-npz vs data/test!")
        prob_keys = [k for k in npz.files if "prob" in k]
        if prob_keys:
            return np.asarray(npz[prob_keys[0]], dtype=np.float32), f"{linear_test_npz.as_posix()}:{prob_keys[0]}"

    model_candidates: list[Path] = []
    if linear_model_path is not None:
        model_candidates.append(linear_model_path)
    else:
        for ext in ("*.joblib", "*.pkl"):
            model_candidates.extend(sorted(Path("artifacts").rglob(ext)))

    for cand in model_candidates:
        if cand.is_file():
            import joblib

            est = joblib.load(cand)
            if hasattr(est, "predict_proba"):
                probs = np.asarray(est.predict_proba(test_df["sent"].tolist()), dtype=np.float32)
                return probs, cand.as_posix()

    return None, None


def run_locked_test_evaluation(
    *,
    confirm_test_lock: bool,
    ckpt_dir: Path,
    thresholds_path: Path | None = None,
    config_path: Path = Path("configs/phobert.yaml"),
    linear_model_path: Path | None = None,
    linear_test_npz: Path | None = None,
    out_metrics_json: Path = Path("artifacts/eval/test_locked_metrics.json"),
    out_probs_npz: Path = Path("artifacts/predictions/test_locked_probs.npz"),
    batch_size: int = 64,
) -> dict[str, Any]:
    """Execute the single-pass locked test evaluation and persist metrics and probabilities."""
    test_df = load_test_split_strict(confirm_test_lock=confirm_test_lock)
    resolved_thr_path = find_t23_threshold_json(thresholds_path)
    threshold_cfg = resolve_thresholds(resolved_thr_path)

    y_true = test_df["sentiment"].to_numpy(dtype=np.int64)
    idx_test = test_df["idx"].to_numpy(dtype=np.int64)
    texts = test_df["sent"].tolist()

    phobert_probs = predict_phobert_probs(
        texts=texts,
        ckpt_dir=ckpt_dir,
        config_path=config_path,
        batch_size=batch_size,
    )
    preds_argmax = apply_decision_rule(phobert_probs, {"mode": "argmax"})
    preds_tuned = apply_decision_rule(phobert_probs, threshold_cfg)

    metrics_argmax = compute_classification_metrics(y_true, preds_argmax)
    metrics_tuned = compute_classification_metrics(y_true, preds_tuned)

    npz_payload: dict[str, np.ndarray] = {
        "idx": idx_test,
        "y_true": y_true,
        "probs_phobert_weighted": phobert_probs,
        "preds_phobert_argmax": preds_argmax,
        "preds_phobert_tuned": preds_tuned,
    }

    linear_probs, linear_source = try_load_linear_test_probs(
        test_df, linear_model_path=linear_model_path, linear_test_npz=linear_test_npz
    )
    linear_section: dict[str, Any] | None = None
    if linear_probs is not None:
        preds_linear = np.argmax(linear_probs, axis=1).astype(np.int64)
        npz_payload["probs_linear"] = linear_probs
        npz_payload["preds_linear"] = preds_linear
        linear_section = {
            "source": linear_source,
            "metrics": compute_classification_metrics(y_true, preds_linear),
            "mcnemar_vs_phobert_tuned": mcnemar_comparison(y_true, preds_linear, preds_tuned),
        }

    git_sha, dirty = _git_info()
    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_sha,
        "working_tree_dirty": dirty,
        "test_split_rows": int(len(test_df)),
        "test_split_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(test_df[["idx", "sent", "sentiment"]], index=False).values.tobytes()
        ).hexdigest(),
        "checkpoint_dir": ckpt_dir.as_posix(),
        "safetensors_sha256": _sha256_file(ckpt_dir / "model.safetensors"),
        "decision_rule": {
            "mode": threshold_cfg["mode"],
            "tau_neutral": threshold_cfg.get("tau_neutral"),
            "multipliers": threshold_cfg.get("multipliers"),
            "source_file": threshold_cfg["source_file"],
        },
        "phobert_weighted_argmax": metrics_argmax,
        "phobert_weighted_tuned": metrics_tuned,
        "mcnemar_argmax_vs_tuned": mcnemar_comparison(y_true, preds_argmax, preds_tuned),
        "linear_baseline": linear_section,
    }

    out_metrics_json.parent.mkdir(parents=True, exist_ok=True)
    out_probs_npz.parent.mkdir(parents=True, exist_ok=True)
    out_metrics_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(out_probs_npz, **npz_payload)
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T3.1 Single-Pass Locked Test Evaluation")
    p.add_argument(
        "--confirm-test-lock",
        action="store_true",
        help="Explicitly unlock data/test for the single-pass final evaluation.",
    )
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("artifacts/checkpoints/phobert_weighted"),
        help="Path to frozen phobert_weighted checkpoint directory.",
    )
    p.add_argument(
        "--thresholds-json",
        type=Path,
        default=None,
        help="Path to T2.3 threshold JSON (auto-detected if omitted).",
    )
    p.add_argument("--config", type=Path, default=Path("configs/phobert.yaml"))
    p.add_argument("--linear-model-path", type=Path, default=None)
    p.add_argument("--linear-test-npz", type=Path, default=None)
    p.add_argument("--out-metrics", type=Path, default=Path("artifacts/eval/test_locked_metrics.json"))
    p.add_argument("--out-probs", type=Path, default=Path("artifacts/predictions/test_locked_probs.npz"))
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = run_locked_test_evaluation(
        confirm_test_lock=args.confirm_test_lock,
        ckpt_dir=args.ckpt_dir,
        thresholds_path=args.thresholds_json,
        config_path=args.config,
        linear_model_path=args.linear_model_path,
        linear_test_npz=args.linear_test_npz,
        out_metrics_json=args.out_metrics,
        out_probs_npz=args.out_probs,
        batch_size=args.batch_size,
    )
    tuned = report["phobert_weighted_tuned"]
    neu = tuned["per_class"]["neutral"]
    print(
        f"[T3.1 Locked Test] n={report['test_split_rows']} | "
        f"Accuracy={tuned['accuracy']:.4f} | Macro-F1={tuned['macro_f1']:.4f} | "
        f"Neutral P/R/F1={neu['precision']:.4f}/{neu['recall']:.4f}/{neu['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
