"""Read-only mapping from sealed historical reports to configured model contracts.

Only metadata/aggregate metrics are read: never the text snapshot, raw splits,
probability arrays, model weights or an evaluation/training function.
"""

import hashlib
import json
import math
from pathlib import Path

from src.data.training_snapshot import training_identity


def _read_pinned(root, reference, sources):
    relative, expected = reference["path"], reference["sha256"]
    payload = (root / relative).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError(f"Metrics evidence digest mismatch: {relative}")
    value = json.loads(payload.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Metrics evidence must be an object: {relative}")
    sources[relative] = actual
    return value


def _performance(values, row_count):
    def score(value):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Recorded metric must be finite and within [0,1]")
        return value
    result = {key: score(values[key]) for key in ("accuracy", "macro_f1", "weighted_f1")}
    per_class = {}
    for name in ("negative", "neutral", "positive"):
        item = values["per_class"][name]
        support = item["support"]
        if type(support) is not int or support < 0:
            raise ValueError("Invalid recorded class support")
        per_class[name] = {key: score(item[key]) for key in ("precision", "recall", "f1")}
        per_class[name]["support"] = support
    if sum(item["support"] for item in per_class.values()) != row_count:
        raise ValueError("Recorded class supports disagree with report row count")
    result["per_class"] = per_class
    return result


def _model_metrics(mid, info, descriptor, common, root, base_sources):
    if descriptor["model_version"] != info.get("model_version") or descriptor["family"] != info.get("family"):
        raise ValueError("Configured model version/family does not match metric evidence")
    if info.get("class_order") != [0, 1, 2] or info.get("decision_probability_space") != "original_model_probabilities":
        raise ValueError("Unsupported configured class order or decision probability space")
    sources = dict(base_sources)
    training = _read_pinned(root, descriptor["training_evidence"], sources)
    transformer = info["family"] == "transformer"
    provenance = training["split_provenance" if transformer else "provenance"]
    train = provenance["splits"]["train"]
    if provenance.get("approved") is not True or train.get("approved") is not True:
        raise ValueError("Unapproved training evidence")
    identity = training_identity(train["snapshot_sha256"], train["source_sha256"], provenance["adjudication_sha256"])
    if identity != info.get("training_snapshot_id") or provenance["adjudication_sha256"] != info.get("adjudication_sha256"):
        raise ValueError("Configured training snapshot/adjudication does not match recorded model")
    if train["snapshot_sha256"] != info.get("training_row_snapshot_sha256"):
        raise ValueError("Configured training row identity does not match evidence")
    report, metadata = common["report"], common["predictions_meta"]
    model_metadata = metadata["models"][descriptor["metadata_key"]]
    rule = {"type": "neutral_threshold", "tau": info["tau_neutral"]}
    if model_metadata["decision_rule"] != rule:
        raise ValueError("Frozen decision rule differs from configured model")
    if transformer:
        registry = _read_pinned(root, descriptor["registry"], sources)
        registry_versions = {f"{prefix}{registry['version']}:{registry['variant_id']}" for prefix in ("", "v")}
        if (info["model_version"] not in registry_versions
                or registry["variant_id"] != mid or registry["safetensors_sha256"] != info.get("artifact_sha256")
                or report["safetensors_sha256"] != info["artifact_sha256"]):
            raise ValueError("Transformer registry/weight identity mismatch")
        expected_id = f"{mid}:seed{provenance['seed']}:{info['artifact_sha256'][:12]}"
        recorded_rule = {"type": report["decision_rule"]["mode"], "tau": report["decision_rule"]["tau_neutral"]}
        values = report["phobert_weighted_tuned"]
    else:
        expected_id = info["model_version"]
        if training["model_ids"][mid] != expected_id:
            raise ValueError("Training evidence model ID mismatch")
        record = report["linear_baselines"][mid]
        if record["model_id"] != expected_id:
            raise ValueError("Test report model ID mismatch")
        recorded_rule, values = record["decision_rule"], record["tuned"]
    if model_metadata["model_id"] != expected_id or recorded_rule != rule:
        raise ValueError("Recorded model identity/decision rule mismatch")
    count = report["test_split_rows"]
    if type(count) is not int or count <= 0:
        raise ValueError("Invalid report test row count")
    return {"evaluation_id": report["evaluation_id"], "evaluated_at_utc": report["evaluated_at_utc"],
            "model_version": info["model_version"], "training_snapshot_id": identity,
            "split": "test", "row_count": count, "decision_rule": rule,
            "source_sha256": sources, "performance": _performance(values, count)}


def recorded_metrics(hub, *, config_path=None):
    root = Path(hub.root)
    sources, common, descriptors, error = {}, {}, {}, None
    try:
        config = json.loads((Path(config_path) if config_path is not None else root / "configs/metrics_evidence.json").read_text(encoding="utf-8"))
        if config.get("schema_version") != 1:
            raise ValueError("Unsupported metrics evidence schema")
        common = {key: _read_pinned(root, config["common"][key], sources) for key in ("ledger", "report", "predictions_meta")}
        ledger, report, metadata = (common[key] for key in ("ledger", "report", "predictions_meta"))
        if ledger.get("status") != "completed" or not report.get("evaluation_id") or report["evaluation_id"] != ledger.get("evaluation_id", ledger.get("result", {}).get("evaluation_id")) or report["evaluation_id"] != metadata.get("evaluation_id"):
            raise ValueError("Metrics evaluation identity is not sealed consistently")
        if metadata.get("class_order") != [0, 1, 2] or metadata.get("locked") is not True or metadata.get("split") != "test":
            raise ValueError("Recorded decision metadata is not a fixed-order locked test evaluation")
        for key in ("report", "predictions_meta"):
            reference = config["common"][key]
            if ledger["result"]["artifact_sha256"].get(reference["path"]) != reference["sha256"]:
                raise ValueError("Recorded report/decision evidence differs from the historical seal")
        descriptors = config["models"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        error = str(exc)
    results = []
    for mid, info in hub.model_info.items():
        record = {"model_id": mid, "available": info["available"],
                  "unavailable_reason": info.get("unavailable_reason"),
                  "metrics_status": "unavailable", "reason": None, "evidence": None}
        try:
            if error:
                raise ValueError(error)
            if mid not in descriptors:
                raise ValueError("No versioned historical metric mapping for this model")
            record["evidence"] = _model_metrics(mid, info, descriptors[mid], common, root, sources)
            record["metrics_status"] = "verified"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            record["reason"] = str(exc)
        results.append(record)
    return {"registry_version": hub.manifest.get("version"), "models": results}
