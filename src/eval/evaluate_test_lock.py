from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from src.models.inference_contract import neutral_predictions, validate_probabilities
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.data.dataset import load_lecturer_splits, resolve_split_paths
from src.data.leakage_guard import sha256_file
from src.features.normalizer import config_digest, load_feature_config
from src.features.phobert_tokenizer import train_snapshot_digest
from src.utils.config import load_config, resolve_path
from src.eval.test_run_guard import TestLockError, reserve_test_run

LABEL_NAMES_EN = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_NAMES_VI = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}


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


def _normalize_probs64(probs: np.ndarray, *, atol: float = 1e-5) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid probability array shape or non-finite values: {arr.shape}")
    if (arr < -1e-7).any() or (arr > 1.0 + 1e-7).any():
        raise ValueError("Probabilities outside [0, 1]")
    arr = np.clip(arr, 0.0, 1.0)
    row_sums = arr.sum(axis=1, keepdims=True)
    if not np.allclose(row_sums, 1.0, atol=atol):
        raise ValueError("Probability rows do not sum to 1 within tolerance")
    return arr / row_sums


def _to_t32_rule(threshold_cfg: dict[str, Any]) -> dict[str, Any]:
    mode = threshold_cfg.get("mode", "argmax")
    if mode == "neutral_threshold":
        return {"type": "neutral_threshold", "tau": float(threshold_cfg["tau_neutral"])}
    return {"type": "argmax"}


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


def resolve_model_threshold(thresholds_path: Path, model_key: str) -> dict[str, Any]:
    """Resolve the frozen T2.3 decision rule for a specific model key."""
    raw = json.loads(thresholds_path.read_text(encoding="utf-8"))

    aliases = [model_key]
    if model_key in ("phobert", "phobert_weighted"):
        aliases = ["phobert_weighted", "phobert", "weighted", "best", "selected", "optimal"]

    for key in aliases:
        sub = raw.get(key)
        if isinstance(sub, dict):
            rule = sub.get("decision_rule")
            if isinstance(rule, dict):
                if rule.get("type") == "argmax":
                    return {
                        "mode": "argmax",
                        "tau_neutral": None,
                        "source_file": thresholds_path.as_posix(),
                        "raw": raw,
                    }
                if rule.get("type") == "neutral_threshold" and isinstance(rule.get("tau"), (int, float)):
                    return {
                        "mode": "neutral_threshold",
                        "tau_neutral": float(rule["tau"]),
                        "source_file": thresholds_path.as_posix(),
                        "raw": raw,
                    }
            for scalar_key in ("tau_neutral", "tau_neutral_star", "best_threshold", "threshold"):
                val = sub.get(scalar_key)
                if val is None and scalar_key in sub:
                    return {
                        "mode": "argmax",
                        "tau_neutral": None,
                        "source_file": thresholds_path.as_posix(),
                        "raw": raw,
                    }
                if isinstance(val, (int, float)):
                    return {
                        "mode": "neutral_threshold",
                        "tau_neutral": float(val),
                        "source_file": thresholds_path.as_posix(),
                        "raw": raw,
                    }

    for key in ("tau_neutral", "tau_neutral_star", "best_threshold", "threshold", "optimal_threshold"):
        if key in raw and isinstance(raw[key], (int, float)):
            return {
                "mode": "neutral_threshold",
                "tau_neutral": float(raw[key]),
                "source_file": thresholds_path.as_posix(),
                "raw": raw,
            }

    for key in ("class_multipliers", "multipliers"):
        if key in raw and isinstance(raw[key], list) and len(raw[key]) == 3:
            return {
                "mode": "class_multipliers",
                "multipliers": [float(x) for x in raw[key]],
                "source_file": thresholds_path.as_posix(),
                "raw": raw,
            }

    raise ValueError(
        f"Unrecognized T2.3 threshold schema for '{model_key}' in {thresholds_path}. "
        f"Top-level keys: {sorted(raw.keys())}"
    )


def resolve_thresholds(thresholds_path: Path) -> dict[str, Any]:
    """Normalize T2.3 threshold JSON for the primary PhoBERT model."""
    return resolve_model_threshold(thresholds_path, "phobert_weighted")


def apply_decision_rule(probs: np.ndarray, threshold_cfg: dict[str, Any]) -> np.ndarray:
    """Convert (N, 3) class probabilities into discrete predictions {0, 1, 2}."""
    probs = validate_probabilities(probs)

    mode = threshold_cfg.get("mode", "argmax")
    if mode == "argmax":
        return np.argmax(probs, axis=1).astype(np.int64)

    if mode == "neutral_threshold":
        return neutral_predictions(probs, threshold_cfg["tau_neutral"])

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
    n01 = int(np.sum((~correct_a) & correct_b))
    n10 = int(np.sum(correct_a & (~correct_b)))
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
            "Download phobert_weighted from Google Drive or pass --ckpt-dir / --phobert-probs-npz."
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
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            all_probs.append(probs)

    return _normalize_probs64(np.vstack(all_probs))


def evaluate_linear_baselines(
    test_df: pd.DataFrame,
    linear_dir: Path = Path("artifacts/checkpoints/linear"),
    linear_test_npz: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load and evaluate both T2.1 linear baselines (logreg and linear_svm) on test_df."""
    from src.models.linear_baselines import ordered_probabilities

    results: dict[str, dict[str, Any]] = {}
    meta_path = linear_dir / "metadata.json"
    meta_ids: dict[str, str] = {}
    if meta_path.is_file():
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_ids = dict(meta_raw.get("model_ids", {}))

    if linear_test_npz is not None and linear_test_npz.is_file():
        with np.load(linear_test_npz, allow_pickle=False) as npz:
            if "idx" in npz.files and not np.array_equal(npz["idx"], test_df["idx"].to_numpy()):
                raise ValueError("idx mismatch in --linear-test-npz vs data/test!")
            for fam in ("logreg", "linear_svm"):
                key = f"probs_{fam}"
                if key in npz.files:
                    probs = _normalize_probs64(npz[key])
                    results[fam] = {
                        "probs": probs,
                        "source": f"{linear_test_npz.as_posix()}:{key}",
                        "model_id": meta_ids.get(fam, f"linear-selected:{fam}"),
                    }

    texts = test_df["sent"].tolist()
    for fam in ("logreg", "linear_svm"):
        if fam in results:
            continue
        cand = linear_dir / f"{fam}.joblib"
        if cand.is_file():
            import joblib

            est = joblib.load(cand)
            probs = _normalize_probs64(ordered_probabilities(est, texts))
            results[fam] = {
                "probs": probs,
                "source": cand.as_posix(),
                "model_id": meta_ids.get(fam, f"linear-selected:{fam}"),
            }

    return results


def run_locked_test_evaluation(
    *,
    confirm_test_lock: bool,
    ckpt_dir: Path,
    thresholds_path: Path | None = None,
    config_path: Path = Path("configs/phobert.yaml"),
    linear_dir: Path = Path("artifacts/checkpoints/linear"),
    linear_test_npz: Path | None = None,
    phobert_probs_npz: Path | None = None,
    out_metrics_json: Path = Path("artifacts/eval/test_locked_metrics.json"),
    out_probs_npz: Path = Path("artifacts/predictions/test_locked_probs.npz"),
    out_t32_dir: Path = Path("artifacts/predictions"),
    batch_size: int = 64,
) -> dict[str, Any]:
    """Execute the single-pass locked test evaluation and persist metrics, probabilities, and T3.2 bundle."""
    output_paths = [out_metrics_json, out_probs_npz,
                    *(out_t32_dir / name for name in ("locked_test_preds.npz", "locked_test_preds.meta.json", "locked_test_snapshot.json"))]
    run_spec = {"checkpoint_dir": str(ckpt_dir.resolve()),
                "thresholds_path": str(thresholds_path.resolve()) if thresholds_path is not None else None,
                "config_path": str(config_path.resolve()), "output_paths": [str(path.resolve()) for path in output_paths]}
    with reserve_test_run(confirm_test_lock=confirm_test_lock, run_spec=run_spec, output_paths=output_paths) as receipt:
        test_df = load_test_split_strict(confirm_test_lock=confirm_test_lock)
        resolved_thr_path = find_t23_threshold_json(thresholds_path)
        threshold_cfg = resolve_model_threshold(resolved_thr_path, "phobert_weighted")

        y_true = test_df["sentiment"].to_numpy(dtype=np.int64)
        idx_test = test_df["idx"].to_numpy(dtype=np.int64)
        texts = test_df["sent"].tolist()

        prior_safetensors_sha: str | None = None
        if out_metrics_json.is_file():
            try:
                prior = json.loads(out_metrics_json.read_text(encoding="utf-8"))
                prior_safetensors_sha = prior.get("safetensors_sha256")
            except Exception:
                prior_safetensors_sha = None

        if ckpt_dir.is_dir():
            phobert_probs = predict_phobert_probs(
                texts=texts,
                ckpt_dir=ckpt_dir,
                config_path=config_path,
                batch_size=batch_size,
            )
            safetensors_sha = _sha256_file(ckpt_dir / "model.safetensors") or prior_safetensors_sha
        elif phobert_probs_npz is not None and phobert_probs_npz.is_file():
            with np.load(phobert_probs_npz, allow_pickle=False) as z:
                if not np.array_equal(z["idx"], idx_test) or not np.array_equal(z["y_true"], y_true):
                    raise ValueError("Saved phobert_probs_npz idx/y_true does not align with locked test split")
                prob_key = "probs_phobert_weighted" if "probs_phobert_weighted" in z.files else "probs_phobert"
                phobert_probs = _normalize_probs64(z[prob_key])
            safetensors_sha = prior_safetensors_sha
        else:
            phobert_probs = predict_phobert_probs(
                texts=texts,
                ckpt_dir=ckpt_dir,
                config_path=config_path,
                batch_size=batch_size,
            )
            safetensors_sha = _sha256_file(ckpt_dir / "model.safetensors")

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

        linear_eval = evaluate_linear_baselines(
            test_df=test_df, linear_dir=linear_dir, linear_test_npz=linear_test_npz
        )
        missing_models = {"logreg", "linear_svm"} - linear_eval.keys()
        if missing_models:
            raise ValueError(f"Final evaluation requires all three frozen models; missing {sorted(missing_models)}")
        linear_section: dict[str, Any] = {}
        for fam in ("logreg", "linear_svm"):
            if fam not in linear_eval:
                continue
            item = linear_eval[fam]
            fam_thr = resolve_model_threshold(resolved_thr_path, fam)
            fam_probs = item["probs"]
            fam_preds_argmax = apply_decision_rule(fam_probs, {"mode": "argmax"})
            fam_preds_tuned = apply_decision_rule(fam_probs, fam_thr)
            npz_payload[f"probs_{fam}"] = fam_probs
            npz_payload[f"preds_{fam}_argmax"] = fam_preds_argmax
            npz_payload[f"preds_{fam}"] = fam_preds_tuned
            linear_section[fam] = {
                "model_id": item["model_id"],
                "source": item["source"],
                "decision_rule": _to_t32_rule(fam_thr),
                "argmax": compute_classification_metrics(y_true, fam_preds_argmax),
                "tuned": compute_classification_metrics(y_true, fam_preds_tuned),
                "mcnemar_argmax_vs_tuned": mcnemar_comparison(y_true, fam_preds_argmax, fam_preds_tuned),
                "mcnemar_vs_phobert_tuned": mcnemar_comparison(y_true, fam_preds_tuned, preds_tuned),
            }

        git_sha, dirty = _git_info()
        now_utc = datetime.now(timezone.utc)
        evaluation_id = f"T3.1-LOCKED-TEST-{now_utc.strftime('%Y%m%dT%H%M%SZ')}"

        report: dict[str, Any] = {
            "evaluation_id": evaluation_id,
            "evaluated_at_utc": now_utc.isoformat(),
            "git_commit": git_sha,
            "working_tree_dirty": dirty,
            "test_split_rows": int(len(test_df)),
            "test_split_sha256": hashlib.sha256(
                pd.util.hash_pandas_object(test_df[["idx", "sent", "sentiment"]], index=False).values.tobytes()
            ).hexdigest(),
            "checkpoint_dir": ckpt_dir.as_posix(),
            "safetensors_sha256": safetensors_sha,
            "decision_rule": {
                "mode": threshold_cfg["mode"],
                "tau_neutral": threshold_cfg.get("tau_neutral"),
                "multipliers": threshold_cfg.get("multipliers"),
                "source_file": threshold_cfg["source_file"],
            },
            "phobert_weighted_argmax": metrics_argmax,
            "phobert_weighted_tuned": metrics_tuned,
            "mcnemar_argmax_vs_tuned": mcnemar_comparison(y_true, preds_argmax, preds_tuned),
            "linear_baselines": linear_section if linear_section else None,
        }

        out_metrics_json.parent.mkdir(parents=True, exist_ok=True)
        out_probs_npz.parent.mkdir(parents=True, exist_ok=True)
        out_metrics_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        np.savez_compressed(out_probs_npz, **npz_payload)

        # Write T3.2 locked bundle when all 3 models (logreg, linear_svm, phobert) are evaluated
        if {"logreg", "linear_svm"}.issubset(linear_section):
            rows = [
                {
                    "split": "test",
                    "idx": int(r["idx"]),
                    "sent": str(r["sent"]),
                    "sentiment": int(r["sentiment"]),
                    "topic": 0,
                }
                for r in test_df.to_dict("records")
            ]
            snap_digest = train_snapshot_digest(rows)
            feat_digest = config_digest(load_feature_config())
            phobert_id = (
                f"phobert_weighted:seed42:{safetensors_sha[:12]}"
                if safetensors_sha
                else "phobert_weighted:seed42"
            )
            model_ids = {
                "logreg": linear_section["logreg"]["model_id"],
                "linear_svm": linear_section["linear_svm"]["model_id"],
                "phobert": phobert_id,
            }
            t32_meta = {
                "schema_version": 1,
                "locked": True,
                "split": "test",
                "evaluation_id": evaluation_id,
                "class_order": [0, 1, 2],
                "snapshot_sha256": snap_digest,
                "feature_config_sha256": feat_digest,
                "models": {
                    "logreg": {
                        "model_id": model_ids["logreg"],
                        "decision_rule": linear_section["logreg"]["decision_rule"],
                    },
                    "linear_svm": {
                        "model_id": model_ids["linear_svm"],
                        "decision_rule": linear_section["linear_svm"]["decision_rule"],
                    },
                    "phobert": {
                        "model_id": model_ids["phobert"],
                        "decision_rule": _to_t32_rule(threshold_cfg),
                    },
                },
            }
            t32_snapshot = {
                "schema_version": 1,
                "approved": True,
                "split": "test",
                "evaluation_id": evaluation_id,
                "snapshot_sha256": snap_digest,
                "model_ids": model_ids,
                "rows": rows,
            }
            out_t32_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_t32_dir / "locked_test_preds.npz",
                idx=idx_test,
                y_true=y_true,
                preds_logreg=npz_payload["preds_logreg"],
                preds_linear_svm=npz_payload["preds_linear_svm"],
                preds_phobert=preds_tuned,
                probs_logreg=npz_payload["probs_logreg"],
                probs_linear_svm=npz_payload["probs_linear_svm"],
                probs_phobert=phobert_probs,
            )
            (out_t32_dir / "locked_test_preds.meta.json").write_text(
                json.dumps(t32_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_t32_dir / "locked_test_snapshot.json").write_text(
                json.dumps(t32_snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

        receipt["result"] = {"evaluation_id": evaluation_id, "test_split_sha256": report["test_split_sha256"],
                             "decision_rule": report["decision_rule"],
                             "artifact_sha256": {str(path.resolve()): _sha256_file(path) for path in output_paths if path.is_file()}}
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
        "--phobert-probs-npz",
        type=Path,
        default=None,
        help="Optional precomputed locked PhoBERT test probabilities NPZ when weights are remote.",
    )
    p.add_argument(
        "--thresholds-json",
        type=Path,
        default=None,
        help="Path to T2.3 threshold JSON (auto-detected if omitted).",
    )
    p.add_argument("--config", type=Path, default=Path("configs/phobert.yaml"))
    p.add_argument("--linear-dir", type=Path, default=Path("artifacts/checkpoints/linear"))
    p.add_argument("--linear-test-npz", type=Path, default=None)
    p.add_argument("--out-metrics", type=Path, default=Path("artifacts/eval/test_locked_metrics.json"))
    p.add_argument("--out-probs", type=Path, default=Path("artifacts/predictions/test_locked_probs.npz"))
    p.add_argument("--out-t32-dir", type=Path, default=Path("artifacts/predictions"))
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = run_locked_test_evaluation(
        confirm_test_lock=args.confirm_test_lock,
        ckpt_dir=args.ckpt_dir,
        thresholds_path=args.thresholds_json,
        config_path=args.config,
        linear_dir=args.linear_dir,
        linear_test_npz=args.linear_test_npz,
        phobert_probs_npz=args.phobert_probs_npz,
        out_metrics_json=args.out_metrics,
        out_probs_npz=args.out_probs,
        out_t32_dir=args.out_t32_dir,
        batch_size=args.batch_size,
    )
    tuned = report["phobert_weighted_tuned"]
    neu = tuned["per_class"]["neutral"]
    print(
        f"[T3.1 Locked Test] n={report['test_split_rows']} | "
        f"PhoBERT Accuracy={tuned['accuracy']:.4f} | Macro-F1={tuned['macro_f1']:.4f} | "
        f"Neutral P/R/F1={neu['precision']:.4f}/{neu['recall']:.4f}/{neu['f1']:.4f}"
    )
    if report.get("linear_baselines"):
        for fam, info in report["linear_baselines"].items():
            m = info["tuned"]
            n_m = m["per_class"]["neutral"]
            print(
                f"  - {fam} (tau={info['decision_rule'].get('tau')}): "
                f"Accuracy={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
                f"Neutral P/R/F1={n_m['precision']:.4f}/{n_m['recall']:.4f}/{n_m['f1']:.4f}"
            )


if __name__ == "__main__":
    main()
