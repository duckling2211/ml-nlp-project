"""Reproducible dev-grid experiment. This command never loads test examples."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import json
import hashlib
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
import yaml

from src.data.feature_splits import load_feature_splits
from src.data.training_snapshot import training_identity
from src.features.normalizer import config_digest, load_feature_config
from src.features.phobert_tokenizer import _validate_train_snapshot, train_snapshot_digest
from src.models.linear_baselines import (candidate_grid, export_models, fit_candidate,
                                         selection_key, validate_frame)
from src.utils.config import load_config, resolve_path


def validate_experiment_provenance(train, dev, provenance):
    validate_frame(train, "train")
    validate_frame(dev, "dev")
    if provenance.get("approved") is not True or provenance.get("seed") != 42 or provenance.get("class_order") != [0, 1, 2]:
        raise ValueError("Experiment requires approved provenance, seed=42 and class_order=[0,1,2]")
    records = train.to_dict("records")
    _validate_train_snapshot(records, provenance.get("splits", {}).get("train", {}))
    tp = provenance["splits"]["train"]
    expected_identity = training_identity(tp["snapshot_sha256"], tp["source_sha256"], tp["adjudication_sha256"])
    if provenance.get("training_snapshot_id") != expected_identity or provenance.get("adjudication_sha256") != tp["adjudication_sha256"]:
        raise ValueError("Missing or stale training snapshot identity/adjudication lineage")
    dp = provenance.get("splits", {}).get("dev", {})
    if dp.get("split") != "dev" or dp.get("approved") is not True or dp.get("row_count") != len(dev) or dp.get("snapshot_sha256") != train_snapshot_digest(dev.to_dict("records")):
        raise ValueError("Stale or invalid dev provenance")
    if set(train.sent.str.normalize("NFC").str.lower().str.split().str.join(" ")) & set(dev.sent.str.normalize("NFC").str.lower().str.split().str.join(" ")):
        raise ValueError("Train/dev overlap is not allowed")


def nested_train_subsets(train, fractions=(.1, .25, .5, .75, 1.0), seed=42):
    validate_frame(train, "train")
    rng = np.random.default_rng(seed)
    class_indices = {c: rng.permutation(np.flatnonzero(train.sentiment.to_numpy() == c)) for c in (0, 1, 2)}
    previous = 0
    for fraction in fractions:
        if not previous < fraction <= 1:
            raise ValueError("Learning-curve fractions must be increasing in (0,1]")
        previous = fraction
        chosen = np.sort(np.concatenate([indices[:max(1, int(np.ceil(len(indices) * fraction)))]
                                         for indices in class_indices.values()]))
        yield fraction, train.iloc[chosen].copy()


def learning_curves(train, dev, winners, *, tfidf_config=None, feature_config=None,
                    segmenter=None, seed=42, run_id="unspecified", fractions=(.1, .25, .5, .75, 1.0)):
    rows = []
    for family, winner in winners.items():
        for fraction, subset in nested_train_subsets(train, fractions, seed):
            row = {"model": family, "run_id": run_id, "fraction": fraction,
                   "requested_train_size": int(np.ceil(len(train) * fraction)), "train_size": len(subset),
                   "dev_size": len(dev), "seed": seed,
                   **{f"class_{c}_count": int((subset.sentiment == c).sum()) for c in (0, 1, 2)}}
            start = time.perf_counter()
            try:
                _, record = fit_candidate(subset, dev, winner["params"], tfidf_config=tfidf_config,
                                          feature_config=feature_config, segmenter=segmenter, seed=seed)
                row.update({"status": record["status"], "converged": record["converged"],
                            "train_accuracy": record["train"]["accuracy"], "dev_accuracy": record["dev"]["accuracy"],
                            "train_macro_f1": record["train"]["macro_f1"], "dev_macro_f1": record["dev"]["macro_f1"]})
            except ValueError as exc:
                row.update(status="infeasible", converged=False, error=str(exc))
            row["elapsed_seconds"] = time.perf_counter() - start
            rows.append(row)
    return pd.DataFrame(rows)


def run_experiment(train, dev, provenance, config, *, output_root=".", feature_config=None,
                   segmenter=None, grid=None, run_id=None, fractions=(.1, .25, .5, .75, 1.0)):
    validate_experiment_provenance(train, dev, provenance)
    features = load_feature_config(feature_config)
    run_id = run_id or datetime.now(timezone.utc).strftime("linear-%Y%m%dT%H%M%S%fZ")
    root = Path(output_root)
    records, models, winners = [], {}, {}
    for number, params in enumerate(list(candidate_grid(config)) if grid is None else grid):
        print(f"[{run_id}] candidate {number + 1}: {params}", flush=True)
        record = {"candidate_id": f"candidate-{number:03d}", "params": deepcopy(params)}
        try:
            model, result = fit_candidate(train, dev, params, tfidf_config=config["tfidf"],
                                          feature_config=features, segmenter=segmenter, seed=42)
            record.update(result)
            family = params["family"]
            if record["converged"] and (family not in winners or selection_key(record) < selection_key(winners[family])):
                winners[family], models[family] = record, model
        except ValueError as exc:
            record.update(status="failed", converged=False, error=str(exc))
        records.append(record)
    missing = {"logreg", "linear_svm"} - models.keys()
    metadata = {"schema_version": 1, "run_id": run_id, "seed": 42, "class_order": [0, 1, 2],
                "decision_rule": "argmax", "provenance": deepcopy(provenance),
                "config": deepcopy(config), "config_sha256": config_digest(config),
                "feature_config": features, "feature_config_sha256": config_digest(features),
                "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "pyvi", "joblib")},
                "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
                "source_files_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in sorted(Path("src").rglob("*.py"))},
                "model_ids": {name: f"{run_id}:{name}" for name in models},
                "selection": "dev Macro-F1 descending, C ascending, unweighted LR, keep/normalize/drop, discourse off/on",
                "calibration": "3 stratified text-group-aware train folds; full pipeline fit inside each fold"}
    exp = root / "artifacts/experiments"
    exp.mkdir(parents=True, exist_ok=True)
    report = {**metadata, "status": "failed" if missing else "running", "candidates": records, "winners": winners}
    (exp / "linear_dev_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    flattened = []
    for r in records:
        row = {"run_id": run_id, "candidate_id": r["candidate_id"], **r["params"], "status": r["status"],
               "converged": r["converged"], "train_count": r.get("train_count", len(train)), "dev_count": len(dev)}
        for split in ("train", "dev"):
            for metric in ("accuracy", "macro_f1"):
                row[f"{split}_{metric}"] = r.get(split, {}).get(metric)
        row["error"] = r.get("error", "")
        flattened.append(row)
    pd.DataFrame(flattened).to_csv(exp / "ablation_matrix.csv", index=False)
    if missing:
        raise ValueError(f"No converged winner for {sorted(missing)}; see failed experiment report")
    curves = learning_curves(train, dev, winners, tfidf_config=config["tfidf"], feature_config=features,
                             segmenter=segmenter, run_id=run_id, fractions=fractions)
    curves.to_csv(exp / "linear_learning_curves.csv", index=False)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs/linear_best.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "run_id": run_id, "selection_metric": "dev_macro_f1", "fit_split": "train",
        "models": {name: record["params"] for name, record in winners.items()},
        "feature_config_sha256": metadata["feature_config_sha256"], "provenance": provenance,
    }, allow_unicode=True, sort_keys=False), encoding="utf-8")
    export_models(models, dev, metadata, root / "artifacts/checkpoints/linear", root / "artifacts/predictions/linear_dev_probs.npz")
    report["status"] = "complete"
    (exp / "linear_dev_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/linear.yaml")
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--features", default="configs/features.yaml")
    parser.add_argument("--output-root", default=".")
    args = parser.parse_args()
    frames, provenance = load_feature_splits(args.base_config)
    report = run_experiment(frames["train"], frames["dev"], provenance, load_config(args.config),
                            output_root=resolve_path(args.output_root), feature_config=load_feature_config(args.features))
    print(json.dumps({name: winner["dev"] for name, winner in report["winners"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
