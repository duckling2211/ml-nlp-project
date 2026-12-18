"""Read saved evidence and render diagnostics. Never train, tune or infer on test."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.features.discourse import DiscourseExtractor
from src.features.normalizer import TextNormalizer, config_digest, load_feature_config
from src.features.phobert_tokenizer import train_snapshot_digest

MODELS = ("logreg", "linear_svm", "phobert")
CLASS_NAMES = ("Tiêu cực", "Trung tính", "Tích cực")


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _input_reference(path):
    path = Path(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _numeric_metrics(frame, columns):
    for column in columns:
        if column not in frame:
            frame[column] = np.nan
        else:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        values = frame[column].dropna()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {column} values")
        if "loss" not in column and (values > 1).any():
            raise ValueError(f"{column} must be in [0,1]")


def read_classical_curves(path):
    frame = pd.read_csv(path)
    required = {"model", "run_id", "train_size", "status"}
    if frame.empty or not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Classical curves need model, run_id, train_size and status")
    frame["train_size"] = pd.to_numeric(frame.train_size, errors="raise")
    if (frame.train_size <= 0).any() or (frame.train_size % 1 != 0).any() or frame.duplicated(["model", "run_id", "train_size"]).any():
        raise ValueError("Invalid or duplicate classical train sizes")
    _numeric_metrics(frame, [f"{split}_{metric}" for split in ("train", "dev") for metric in ("accuracy", "macro_f1")])
    return frame


def read_epoch_logs(path, summary_path=None):
    frame = pd.read_csv(path)
    required = {"model", "run_id", "loss_variant", "epoch"}
    if not required.issubset(frame.columns) and {"variant_id", "loss_name", "epoch"}.issubset(frame.columns):
        summary_path = Path(summary_path) if summary_path else Path(path).with_name("phobert_dev_summary.json")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("task") != "T2.2" or not summary.get("git_commit") or not summary.get("generated_at_utc"):
            raise ValueError("Native T2.2 logs require summary commit and run timestamp")
        results = summary.get("results", [])
        variants = [result["variant_id"] for result in results]
        if len(variants) != len(set(variants)) or set(variants) != set(frame.variant_id):
            raise ValueError("Epoch log variants differ from T2.2 summary")
        frame["model"] = "phobert"
        frame["run_id"] = f"phobert:{summary['git_commit']}:{summary['generated_at_utc']}"
        # Keep focal gamma variants distinct instead of collapsing both into 'focal'.
        frame["loss_variant"] = frame.variant_id
        for result in results:
            mask = frame.variant_id == result["variant_id"]
            group = frame.loc[mask]
            best = group.loc[group.dev_macro_f1.idxmax()]
            if not group.loss_name.eq(result["loss_name"]).all() or best.epoch != result["best_epoch"]:
                raise ValueError("Best epoch/loss identity differs from T2.2 summary")
            for metric in ("dev_loss", "dev_accuracy", "dev_macro_f1", "train_macro_f1"):
                if not np.isclose(best[metric], result[metric], atol=5e-7, rtol=0):
                    raise ValueError(f"Epoch {metric} differs from T2.2 summary")
            frame.loc[mask, "best_epoch"] = result["best_epoch"]
        frame.attrs["summary_path"] = str(summary_path)
    if frame.empty or not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Epoch logs need model, run_id, loss_variant and epoch")
    frame["epoch"] = pd.to_numeric(frame.epoch, errors="raise")
    if (frame.epoch <= 0).any() or (frame.epoch % 1 != 0).any() or frame.duplicated(["model", "run_id", "loss_variant", "epoch"]).any():
        raise ValueError("Invalid or duplicate epochs")
    _numeric_metrics(frame, [f"{split}_{metric}" for split in ("train", "dev") for metric in ("loss", "accuracy", "macro_f1")])
    if "best_epoch" in frame:
        frame["best_epoch"] = pd.to_numeric(frame.best_epoch, errors="raise")
        for _, group in frame.groupby(["model", "run_id", "loss_variant"]):
            best = group.best_epoch.dropna().unique()
            if len(best) > 1 or (len(best) and best[0] not in group.epoch.values):
                raise ValueError("Best epoch must identify one recorded epoch per run")
    return frame


def _training_summary(group, x_column, identity):
    group = group.sort_values(x_column)
    summary = {**identity, "axis": x_column, "point_count": len(group), "latest": {}, "changes": {}}
    for metric in ("loss", "accuracy", "macro_f1"):
        train_col, dev_col = f"train_{metric}", f"dev_{metric}"
        if train_col not in group or dev_col not in group:
            continue
        valid = group.dropna(subset=[train_col, dev_col])
        if valid.empty:
            summary["latest"][metric] = {"status": "missing"}
            continue
        last = valid.iloc[-1]
        summary["latest"][metric] = {"x": int(last[x_column]), "train": float(last[train_col]),
                                     "dev": float(last[dev_col]), "train_minus_dev": float(last[train_col] - last[dev_col])}
        summary["changes"][metric] = {"train_last_minus_first": float(valid[train_col].iloc[-1] - valid[train_col].iloc[0]),
                                      "dev_last_minus_first": float(valid[dev_col].iloc[-1] - valid[dev_col].iloc[0])}
    summary["interpretation"] = (
        "Train/dev gaps and trends are descriptive evidence for fit diagnosis. "
        "A growing train advantage with falling dev performance is consistent with overfitting; "
        "low performance on both needs comparison to the majority baseline and model capacity. "
        "Dropout/L2/early-stopping effects require controlled comparisons."
    )
    if "best_epoch" in group and group.best_epoch.notna().any():
        summary["best_epoch"] = int(group.best_epoch.dropna().iloc[0])
        selected = group[group[x_column] == summary["best_epoch"]].iloc[0]
        summary["selected_epoch_metrics"] = {
            metric: {split: float(selected[f"{split}_{metric}"]) for split in ("train", "dev")}
            for metric in ("accuracy", "macro_f1")
            if all(pd.notna(selected.get(f"{split}_{metric}")) for split in ("train", "dev"))
        }
    if "stopped_early" in group:
        values = group.stopped_early.dropna().astype(str).str.lower().unique()
        if any(value not in ("true", "false") for value in values) or len(values) > 1:
            raise ValueError("stopped_early must be one consistent boolean per run")
        summary["stopped_early"] = bool(len(values) and values[0] == "true")
    if "status" in group:
        summary["statuses"] = group.status.value_counts().to_dict()
    return summary


def plot_training_diagnostics(*, linear_path=None, epoch_path=None, epoch_summary_path=None,
                               output="docs/figures/learning_curves.png",
                               summary_output="artifacts/error_analysis/diagnostics_summary.json"):
    groups, inputs, missing = [], [], []
    if linear_path is not None:
        frame = read_classical_curves(linear_path)
        groups.extend(("classical", {"model": str(key[0]), "run_id": str(key[1])}, group)
                      for key, group in frame.groupby(["model", "run_id"]))
        inputs.append(_input_reference(linear_path))
    else:
        missing.append("linear_learning_curves")
    if epoch_path is not None:
        frame = read_epoch_logs(epoch_path, epoch_summary_path)
        groups.extend(("phobert", {"model": str(key[0]), "run_id": str(key[1]), "loss_variant": str(key[2])}, group)
                      for key, group in frame.groupby(["model", "run_id", "loss_variant"]))
        inputs.append(_input_reference(epoch_path))
        if "summary_path" in frame.attrs:
            inputs.append(_input_reference(frame.attrs["summary_path"]))
    else:
        missing.append("phobert_epoch_logs")
    if not groups:
        raise ValueError("At least one saved training artifact is required")
    plt = _pyplot()
    columns = 3 if any(kind == "phobert" for kind, _, _ in groups) else 2
    figure, axes = plt.subplots(len(groups), columns, figsize=(5.4 * columns, 3.9 * len(groups)), squeeze=False)
    summaries = []
    for row, (kind, identity, group) in enumerate(groups):
        x_column = "train_size" if kind == "classical" else "epoch"
        group = group.sort_values(x_column)
        metrics = ("accuracy", "macro_f1", None) if kind == "classical" else ("loss", "accuracy", "macro_f1")
        for axis, metric in zip(axes[row], metrics):
            title = identity["model"] + (" / " + identity["loss_variant"] if "loss_variant" in identity else "")
            if metric is None:
                axis.axis("off")
                counts = group.status.value_counts().to_dict()
                axis.text(.05, .7, f"{title}\nSample-size learning curve\nStatus counts: {counts}\nEpoch loss is not recorded for this model.", transform=axis.transAxes, wrap=True)
                continue
            missing_metrics = []
            for split, color in [("train", "#27648c"), ("dev", "#b85531")]:
                col = f"{split}_{metric}"
                if group[col].notna().any():
                    axis.plot(group[x_column], group[col], marker="o", label=split, color=color)
                else:
                    missing_metrics.append(col)
            if missing_metrics:
                axis.text(.03, .05, "Missing: " + ", ".join(missing_metrics), transform=axis.transAxes, fontsize=8)
            if kind == "phobert" and "best_epoch" in group and group.best_epoch.notna().any():
                axis.axvline(group.best_epoch.dropna().iloc[0], ls="--", color="#666666", label="best epoch")
            axis.set(title=f"{title}: {metric}", xlabel="Train samples" if kind == "classical" else "Epoch", ylabel=metric)
            if kind == "phobert" and "stopped_early" in group and group.stopped_early.astype(str).str.lower().eq("true").all():
                axis.text(.97, .97, "early stopping", ha="right", va="top", transform=axis.transAxes, fontsize=8)
            axis.grid(alpha=.2)
            handles, _ = axis.get_legend_handles_labels()
            if handles:
                axis.legend()
        summaries.append(_training_summary(group, x_column, identity))
    figure.suptitle("Train / validation learning curves", fontsize=16)
    caption = ("Figure: saved train/dev evidence; sample-size and epoch axes are distinct. Missing metrics are not estimated."
               if epoch_path else "Figure: models refit on nested train subsets; dev is fixed. PhoBERT epoch logs are pending.")
    figure.text(.5, .012, caption, ha="center", fontsize=8)
    figure.tight_layout(rect=(0, .04, 1, .95))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    summary = {"schema_version": 1, "scope": "training_only", "inputs": inputs, "training": summaries,
               "missing_inputs": missing, "test_status": "not_requested"}
    _json(summary_output, summary)
    return figure, summary


def load_locked_predictions(prediction_path, metadata_path, snapshot_path, *, feature_config=None):
    """Align saved predictions to a T3.1-approved text snapshot before producing any outputs."""
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    config = load_feature_config(feature_config)
    if not isinstance(metadata, dict) or not isinstance(snapshot, dict):
        raise ValueError("Locked metadata and snapshot must be JSON objects")
    order = metadata.get("class_order")
    if type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1 or metadata.get("locked") is not True or metadata.get("split") != "test" or order != [0, 1, 2] or any(type(c) is not int for c in order):
        raise ValueError("A schema-version-1 locked test evaluation with fixed class order is required")
    evaluation_id = metadata.get("evaluation_id")
    if not isinstance(evaluation_id, str) or not evaluation_id or snapshot.get("evaluation_id") != evaluation_id:
        raise ValueError("Test evaluation lock identity mismatch")
    if snapshot.get("approved") is not True or snapshot.get("split") != "test" or type(snapshot.get("schema_version")) is not int or snapshot["schema_version"] != 1:
        raise ValueError("An approved immutable test snapshot is required")
    if metadata.get("feature_config_sha256") != config_digest(config):
        raise ValueError("Frozen feature rule version/config mismatch")
    models = metadata.get("models", {})
    if not isinstance(models, dict) or set(models) != set(MODELS):
        raise ValueError("Locked diagnostics require all three selected model identities")
    expected_models = snapshot.get("model_ids", {})
    if not isinstance(expected_models, dict):
        raise ValueError("Snapshot model_ids must be a mapping")
    for name, model in models.items():
        if not isinstance(model, dict) or not isinstance(model.get("model_id"), str) or not model["model_id"] or model["model_id"] != expected_models.get(name):
            raise ValueError("Frozen model version mismatch")
        rule = model.get("decision_rule", {})
        if not isinstance(rule, dict) or rule.get("type") not in ("argmax", "neutral_threshold"):
            raise ValueError("Missing or unsupported frozen decision rule")
        if rule["type"] == "neutral_threshold" and (type(rule.get("tau")) not in (int, float) or not 0 <= rule["tau"] <= 1):
            raise ValueError("Invalid frozen neutral threshold")
    rows = snapshot.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Test snapshot must contain original rows")
    for row in rows:
        if not isinstance(row, dict) or not {"split", "idx", "sent", "sentiment", "topic"}.issubset(row):
            raise ValueError("Invalid test snapshot row schema")
        if row["split"] != "test" or type(row["topic"]) is not int or row["topic"] != 0 or type(row["idx"]) is not int or row["idx"] < 0 or type(row["sentiment"]) is not int or row["sentiment"] not in (0, 1, 2) or not isinstance(row["sent"], str):
            raise ValueError("Invalid test snapshot identities, topics or labels")
    digest = train_snapshot_digest(rows)
    if metadata.get("snapshot_sha256") != digest or snapshot.get("snapshot_sha256") != digest:
        raise ValueError("Locked test split provenance mismatch")
    expected_idx = np.array([row["idx"] for row in rows])
    expected_y = np.array([row["sentiment"] for row in rows])
    if len(np.unique(expected_idx)) != len(rows):
        raise ValueError("Duplicate test row identities")
    with np.load(prediction_path, allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    for key, expected in [("idx", expected_idx), ("y_true", expected_y)]:
        value = arrays.get(key)
        if value is None or not np.issubdtype(value.dtype, np.integer) or not np.array_equal(value, expected):
            raise ValueError(f"Saved {key} does not match approved test row alignment")
    for name in MODELS:
        pred = arrays.get(f"preds_{name}")
        if pred is None or pred.shape != expected_y.shape or not np.issubdtype(pred.dtype, np.integer) or not np.isin(pred, [0, 1, 2]).all():
            raise ValueError(f"Missing or invalid saved predictions for {name}; inference is not allowed")
        probs = arrays.get(f"probs_{name}")
        if probs is not None:
            if probs.shape != (len(rows), 3) or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any() or not np.allclose(probs.sum(axis=1), 1, atol=1e-8):
                raise ValueError("Invalid saved test probabilities")
            rule = models[name]["decision_rule"]
            if rule["type"] == "argmax":
                expected = probs.argmax(axis=1)
            else:
                expected = np.where(probs[:, 1] >= rule["tau"], 1, np.where(probs[:, 0] >= probs[:, 2], 0, 2))
            if not np.array_equal(expected, pred):
                raise ValueError("Saved predictions disagree with the frozen decision rule")
    return arrays, metadata, snapshot, config


def plot_locked_test_diagnostics(prediction_path, metadata_path, snapshot_path, *,
                                  output_dir=".", feature_config=None, training_summary_path=None):
    arrays, metadata, snapshot, config = load_locked_predictions(
        prediction_path, metadata_path, snapshot_path, feature_config=feature_config)
    extractor, normalizer = DiscourseExtractor(config), TextNormalizer(config)
    plt = _pyplot()
    figure, axes = plt.subplots(3, 2, figsize=(12, 14))
    all_errors, model_summaries = [], {}
    for row_index, name in enumerate(MODELS):
        predicted = arrays[f"preds_{name}"]
        cm = confusion_matrix(arrays["y_true"], predicted, labels=[0, 1, 2])
        totals = cm.sum(axis=1, keepdims=True)
        normalized = np.divide(cm, totals, out=np.zeros_like(cm, dtype=float), where=totals != 0)
        for axis, matrix, title in [(axes[row_index, 0], cm, "Counts"), (axes[row_index, 1], normalized, "Fraction of true class")]:
            axis.imshow(matrix, cmap="Blues", vmin=0, vmax=None if title == "Counts" else 1)
            for i in range(3):
                for j in range(3):
                    color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
                    axis.text(j, i, str(matrix[i, j]) if title == "Counts" else f"{matrix[i, j]:.2f}", ha="center", va="center", color=color)
            axis.set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                     xlabel="Predicted label", ylabel="True label", title=f"{name}: {title}")
        errors = []
        pairs = Counter()
        for position in np.flatnonzero(predicted != arrays["y_true"]):
            source = snapshot["rows"][int(position)]
            tags = [key for key, value in extractor.extract(source["sent"]).items() if value]
            spans = normalizer.normalize(source["sent"]).spans
            tags.extend(sorted({"special_" + span.kind for span in spans}))
            if len(source["sent"].split()) <= 6:
                tags.append("short_fragment")
            true, pred = int(arrays["y_true"][position]), int(predicted[position])
            pairs[(true, pred)] += 1
            probs = arrays.get(f"probs_{name}")
            errors.append({"model": name, "model_id": metadata["models"][name]["model_id"],
                           "evaluation_id": metadata["evaluation_id"], "split": "test", "idx": int(source["idx"]),
                           "text": source["sent"], "y_true": true, "y_pred": pred,
                           "decision_rule": metadata["models"][name]["decision_rule"],
                           "probabilities": None if probs is None else probs[position].tolist(),
                           "tags": tags, "hypothesis": "Lexical tags identify candidates for human review; they do not establish the cause of this error."})
        errors.sort(key=lambda item: item["idx"])
        representatives = {f"{a}->{b}": [e["idx"] for e in errors if e["y_true"] == a and e["y_pred"] == b][:5]
                           for a, b in sorted(pairs)}
        model_summaries[name] = {"confusion_matrix": cm.tolist(), "row_normalized": normalized.tolist(),
                                 "zero_support_classes": np.flatnonzero(totals.ravel() == 0).tolist(),
                                 "accuracy": float((predicted == arrays["y_true"]).mean()),
                                 "error_count": len(errors), "neutral_errors": sum(e["y_true"] == 1 for e in errors),
                                 "confusion_pairs": [{"true": a, "predicted": b, "count": n} for (a, b), n in sorted(pairs.items(), key=lambda p: (-p[1], p[0]))],
                                 "representative_indices": representatives, **metadata["models"][name]}
        denom = cm.sum(axis=0) + cm.sum(axis=1)
        f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(3), where=denom != 0)
        model_summaries[name]["macro_f1"] = float(f1.mean())
        model_summaries[name]["f1_per_class"] = {str(c): float(value) for c, value in enumerate(f1)}
        all_errors.extend(errors)
    figure.suptitle("Locked test confusion matrices — " + metadata["evaluation_id"], fontsize=14)
    figure.text(.5, .01, "Figure: rows = true labels; columns = saved final predictions. Zero-support rows normalize to zero.", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .03, 1, .97))
    root = Path(output_dir)
    output = root / "docs/figures/confusion_matrix_test.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    references = [_input_reference(p) for p in (prediction_path, metadata_path, snapshot_path)]
    _json(root / "artifacts/error_analysis/test_error_cases.json", {
        "schema_version": 1, "evaluation_id": metadata["evaluation_id"], "inputs": references,
        "feature_config_sha256": config_digest(config), "errors": all_errors})
    summary = {"schema_version": 1, "scope": "locked_test", "evaluation_id": metadata["evaluation_id"],
               "inputs": references, "models": model_summaries,
               "comparison_note": "Train/dev/test may have different sample populations and decision rules; test observations do not change fitted models or thresholds."}
    if training_summary_path is not None:
        training = json.loads(Path(training_summary_path).read_text(encoding="utf-8"))
        summary["training"] = training["training"]
        summary["training_inputs"] = training["inputs"]
        summary["recorded_comparisons"] = []
        for item in training["training"]:
            if item["model"] not in model_summaries:
                continue
            test = model_summaries[item["model"]]
            if item["model"] == "phobert":
                selected_variant = test.get("loss_variant")
                if selected_variant is None and test["model_id"].startswith("phobert_"):
                    selected_variant = test["model_id"].split(":", 1)[0].removeprefix("phobert_")
                if selected_variant != item.get("loss_variant"):
                    continue
            elif test["model_id"] != f"{item['run_id']}:{item['model']}":
                continue
            for metric in ("accuracy", "macro_f1"):
                latest = item.get("selected_epoch_metrics", item["latest"]).get(metric, {})
                if "train" in latest:
                    summary["recorded_comparisons"].append({
                        "model": item["model"], "training_run_id": item["run_id"], "metric": metric,
                        "loss_variant": item.get("loss_variant"), "best_epoch": item.get("best_epoch"),
                        "train": latest["train"], "dev": latest["dev"], "test": test[metric],
                        "train_minus_test": latest["train"] - test[metric],
                        "test_model_id": test["model_id"], "test_decision_rule": test["decision_rule"],
                    })
    _json(root / "artifacts/error_analysis/diagnostics_summary.json", summary)
    return figure, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear-curves")
    parser.add_argument("--epoch-logs")
    parser.add_argument("--epoch-summary", help="Summary for native T2.2 variant_id/loss_name logs")
    parser.add_argument("--predictions")
    parser.add_argument("--metadata")
    parser.add_argument("--snapshot")
    parser.add_argument("--output-root", default=".")
    args = parser.parse_args()
    test_args = (args.predictions, args.metadata, args.snapshot)
    if any(test_args) and not all(test_args):
        parser.error("--predictions, --metadata and --snapshot are required together; inference is never substituted")
    root = Path(args.output_root)
    summary_path = root / "artifacts/error_analysis/diagnostics_summary.json"
    if args.linear_curves or args.epoch_logs:
        plot_training_diagnostics(linear_path=args.linear_curves, epoch_path=args.epoch_logs, epoch_summary_path=args.epoch_summary,
                                  output=root / "docs/figures/learning_curves.png", summary_output=summary_path)
    if all(test_args):
        plot_locked_test_diagnostics(*test_args, output_dir=root,
                                      training_summary_path=summary_path if args.linear_curves or args.epoch_logs else None)
    if not (args.linear_curves or args.epoch_logs or all(test_args)):
        parser.error("Supply saved training evidence or a complete locked test artifact bundle")


if __name__ == "__main__":
    main()
