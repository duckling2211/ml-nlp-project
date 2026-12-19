"""Explicit allowlist: no datasets, tokenizers, weights or inference are opened."""
import csv
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from api.metrics_evidence import recorded_metrics


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assemble(root):
    root = Path(root)
    inventory = json.loads((root / "report/evidence_sources.json").read_text(encoding="utf-8"))
    for path, expected in inventory["sources"].items():
        # Restrict even a modified inventory to presentation artifacts and configs.
        if (Path(path).is_absolute() or ".." in Path(path).parts
                or not path.startswith(("artifacts/", "docs/", "configs/", "models/registry/"))
                or Path(path).suffix not in {".json", ".csv", ".yaml", ".png", ".npz"}
                or any(s in path for s in ("snapshot", "data/", "checkpoint"))
                or (path.endswith(".npz") and path != "artifacts/predictions/locked_test_preds.npz")):
            raise ValueError(f"Forbidden report input: {path}")
        if digest(root / path) != expected:
            raise ValueError(f"Evidence digest mismatch: {path}")

    def load(path):
        if path not in inventory["sources"]:
            raise ValueError(f"Unpinned input: {path}")
        return json.loads((root / path).read_text(encoding="utf-8"))

    def rows(path):
        if path not in inventory["sources"]:
            raise ValueError(f"Unpinned input: {path}")
        return list(csv.DictReader(io.StringIO((root / path).read_text(encoding="utf-8-sig"))))

    inference = load("configs/inference.json")
    mids = ("logreg", "linear_svm", "phobert_weighted")
    hub = SimpleNamespace(root=root, manifest={"version": inference["registry_version"]},
                          model_info={mid: dict(inference["models"][mid], available=False) for mid in mids})
    verified = recorded_metrics(hub)["models"]
    if any(m["metrics_status"] != "verified" for m in verified):
        raise ValueError(f"Unverified historical metrics: {verified}")
    # The shared adapter opens additional pinned references; require all in this manifest too.
    for model in verified:
        for path, sha in model["evidence"]["source_sha256"].items():
            if inventory["sources"].get(path) != sha:
                raise ValueError(f"Adapter source missing from report inventory: {path}")
    linear = load("artifacts/experiments/linear_dev_metrics.json")
    phobert = load("artifacts/experiments/phobert_dev_summary.json")
    if linear["model_ids"] != {m: inference["models"][m]["model_version"] for m in mids[:2]}:
        raise ValueError("Linear training model identity mismatch")
    if linear["provenance"] != load("artifacts/predictions/linear_dev_probs.meta.json")["provenance"]:
        raise ValueError("Linear training provenance mismatch")
    report = load("artifacts/eval/test_locked_metrics.json")
    metadata = load("artifacts/predictions/locked_test_preds.meta.json")
    errors = load("artifacts/error_analysis/test_error_cases.json")
    if errors["evaluation_id"] != report["evaluation_id"]:
        raise ValueError("Error examples evaluation identity mismatch")
    array_path = "artifacts/predictions/locked_test_preds.npz"
    ledger = load("artifacts/eval/test_evaluation_ledger.json")
    if ledger["result"]["artifact_sha256"].get(array_path) != inventory["sources"][array_path]:
        raise ValueError("Prediction bundle is not sealed")
    examples = []
    with np.load(root / array_path, allow_pickle=False) as arrays:
        for model in ("logreg", "phobert"):
            selected = {"logreg": (27, 55), "phobert": (57, 123)}[model]
            candidates = [e for e in errors["errors"] if e["model"] == model and e["idx"] in selected]
            if len(candidates) != len(selected):
                raise ValueError("Missing approved illustrative error example")
            for e in candidates:
                if e["model_id"] != metadata["models"][model]["model_id"] or e["decision_rule"] != metadata["models"][model]["decision_rule"]:
                    raise ValueError("Error example model/rule mismatch")
                positions = np.flatnonzero(arrays["idx"] == e["idx"])
                if len(positions) != 1:
                    raise ValueError("Error example index not unique")
                i = positions[0]
                if int(arrays["y_true"][i]) != e["y_true"] or int(arrays[f"preds_{model}"][i]) != e["y_pred"] or e["y_true"] == e["y_pred"]:
                    raise ValueError("Error example labels differ from sealed predictions")
                examples.append({k: e[k] for k in ("model", "idx", "text", "y_true", "y_pred")})
    models = []
    for item in verified:
        mid, evidence = item["model_id"], item["evidence"]
        values = report["phobert_weighted_tuned"] if mid == "phobert_weighted" else report["linear_baselines"][mid]["tuned"]
        cm = values["confusion_matrix"]
        supports = [evidence["performance"]["per_class"][name]["support"] for name in ("negative", "neutral", "positive")]
        if [sum(row) for row in cm] != supports:
            raise ValueError("Confusion matrix supports differ from metrics")
        models.append(dict(id=mid, **evidence, confusion_matrix=cm))
    profile = load("artifacts/eda/subword_length_profile.json")
    if profile["split"] != "train" or profile["sample_count"] != phobert["n_train"]:
        raise ValueError("Token profile population mismatch")
    splits = rows("docs/tables/data_split_stats.csv")
    for row, count in zip(splits[:3], (phobert["n_train"], phobert["n_dev"], report["test_split_rows"]), strict=True):
        if int(row["n"]) != count or sum(int(row[f"n_{k}"]) for k in ("tiêu cực", "trung tính", "tích cực")) != count:
            raise ValueError("Split table disagrees with recorded population")
    epochs = rows("artifacts/experiments/phobert_epoch_logs.csv")
    for result in phobert["results"]:
        selected = [r for r in epochs if r["variant_id"] == result["variant_id"] and int(r["epoch"]) == result["best_epoch"]]
        if len(selected) != 1 or float(selected[0]["dev_macro_f1"]) != result["dev_macro_f1"]:
            raise ValueError("PhoBERT summary differs from epoch log")
    curves = rows("artifacts/experiments/linear_learning_curves.csv")
    if any(r["run_id"] != linear["run_id"] or int(r["dev_size"]) != phobert["n_dev"] for r in curves):
        raise ValueError("Learning curve run/population mismatch")
    appendix_path = "artifacts/diagnostics_v1_appendix/appendix_v1_summary.json"
    appendix = load(appendix_path)
    if appendix.get("schema_version") != 1:
        raise ValueError("Unsupported appendix schema version")
    if appendix["locked_test_bootstrap"]["n_samples"] != report["test_split_rows"]:
        raise ValueError("Appendix locked-test population mismatch")
    required_appendix_inputs = {
        "artifacts/predictions/locked_test_preds.npz",
        "artifacts/predictions/locked_test_preds.meta.json",
        "artifacts/eval/test_locked_metrics.json",
        "artifacts/predictions/linear_dev_probs.npz",
        "artifacts/predictions/linear_dev_probs.meta.json",
        "artifacts/predictions/phobert_dev_probs.npz",
        "artifacts/predictions/phobert_dev_probs.meta.json",
        "artifacts/experiments/phobert_sensitivity.json",
        "configs/inference.json",
    }
    appendix_inputs = appendix.get("inputs_sha256", {})
    missing_inputs = sorted(required_appendix_inputs - set(appendix_inputs))
    if missing_inputs:
        raise ValueError(f"Appendix inputs_sha256 missing required keys: {missing_inputs}")
    for dep_key, expected_sha in appendix_inputs.items():
        if (Path(dep_key).is_absolute() or ".." in Path(dep_key).parts
                or not dep_key.startswith(("artifacts/", "configs/"))):
            raise ValueError(f"Forbidden appendix input: {dep_key}")
        if dep_key in inventory["sources"] and inventory["sources"][dep_key] != expected_sha:
            raise ValueError(f"Appendix input digest mismatch vs inventory: {dep_key}")
        dep_path = root / dep_key
        if not dep_path.is_file():
            raise ValueError(f"Appendix input file missing: {dep_key}")
        if digest(dep_path) != expected_sha:
            raise ValueError(f"Appendix input digest mismatch: {dep_key}")
    point_checks = appendix["locked_test_bootstrap"]["point_checks"]
    for item in models:
        ap_key = "phobert_weighted_tuned" if item["id"] == "phobert_weighted" else f"{item['id']}_tuned"
        ap_macro = point_checks[ap_key]["raw_summarize"]["macro_f1"]
        ap_acc = point_checks[ap_key]["raw_summarize"]["accuracy"]
        if (abs(ap_macro - item["performance"]["macro_f1"]) > 1e-6
                or abs(ap_acc - item["performance"]["accuracy"]) > 1e-6):
            raise ValueError(f"Appendix point estimate mismatch for {item['id']}")
    return {"models": models, "splits": splits, "epochs": epochs, "curves": curves,
            "appendix": appendix,
            "architecture": rows("docs/tables/model_architecture_specs.csv"),
            "profile": profile, "linear": linear["winners"], "phobert": phobert,
            "examples": examples, "evaluation_id": report["evaluation_id"],
            "sources": inventory["sources"], "excluded": inventory["excluded"],
            "limitations": inventory["limitations"],
            "claim_sources": {
                "data": ["docs/tables/data_split_stats.csv"],
                "preprocessing": ["artifacts/eda/subword_length_profile.json", "configs/features.yaml"],
                "architecture": ["docs/tables/model_architecture_specs.csv"],
                "training": ["artifacts/experiments/linear_dev_metrics.json", "artifacts/experiments/phobert_dev_summary.json", "artifacts/experiments/phobert_epoch_logs.csv", "artifacts/experiments/linear_learning_curves.csv"],
                "test": ["artifacts/eval/test_locked_metrics.json", "artifacts/eval/test_evaluation_ledger.json", "artifacts/predictions/locked_test_preds.meta.json"],
                "error_examples": ["artifacts/error_analysis/test_error_cases.json", array_path],
                "appendix": [appendix_path]}}
