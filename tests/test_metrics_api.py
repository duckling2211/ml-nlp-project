"""Sealed historical metric mapping with no model/test evaluation."""

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import ModelHub, create_app
from src.data.training_snapshot import training_identity
from tests.test_inference_contract import contract, make_hub


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def metric_setup(tmp_path, contract):
    source = {name: "c" * 64 for name in ("sents.txt", "sentiments.txt", "topics.txt")}
    identity = training_identity("a" * 64, source, "b" * 64)
    prov = {"approved": True, "seed": 42, "adjudication_sha256": "b" * 64,
            "splits": {"train": {"approved": True, "snapshot_sha256": "a" * 64, "source_sha256": source}}}
    ids = {"logreg": "fixture-v1:logreg", "linear_svm": "fixture-v1:linear_svm"}
    training = save(tmp_path / "training.json", {"provenance": prov, "split_provenance": prov, "model_ids": ids})
    registry = save(tmp_path / "registry.json", {"version": "1.2.3", "variant_id": "phobert_weighted", "safetensors_sha256": "d" * 64})
    rule = {"type": "neutral_threshold", "tau": .51}
    metadata = save(tmp_path / "metadata.json", {"evaluation_id": "fixture-eval", "locked": True, "split": "test", "class_order": [0, 1, 2],
        "models": {**{mid: {"model_id": version, "decision_rule": rule} for mid, version in ids.items()},
                   "phobert": {"model_id": "phobert_weighted:seed42:" + "d" * 12, "decision_rule": rule}}})
    values = {"accuracy": .5, "macro_f1": .5, "weighted_f1": .5,
              "per_class": {name: {"precision": .5, "recall": .5, "f1": .5, "support": 1} for name in ("negative", "neutral", "positive")}}
    report = save(tmp_path / "report.json", {"evaluation_id": "fixture-eval", "evaluated_at_utc": "fixture-time", "test_split_rows": 3,
        "safetensors_sha256": "d" * 64, "decision_rule": {"mode": "neutral_threshold", "tau_neutral": .51},
        "phobert_weighted_tuned": values,
        "linear_baselines": {mid: {"model_id": version, "decision_rule": rule, "tuned": values} for mid, version in ids.items()}})
    ledger = save(tmp_path / "ledger.json", {"status": "completed", "evaluation_id": "fixture-eval", "result": {
        "artifact_sha256": {item["path"]: item["sha256"] for item in (metadata, report)}}})
    infos, descriptors = {}, {}
    for mid in ("logreg", "linear_svm", "phobert_weighted"):
        transformer = mid == "phobert_weighted"
        info = {**contract, "model_version": "1.2.3:phobert_weighted" if transformer else ids[mid],
                "training_snapshot_id": identity, "training_row_snapshot_sha256": "a" * 64,
                "family": "transformer" if transformer else "linear", "artifact_sha256": "d" * 64 if transformer else contract["artifact_sha256"]}
        infos[mid] = info
        descriptors[mid] = {"model_version": info["model_version"], "family": info["family"],
                            "metadata_key": "phobert" if transformer else mid, "training_evidence": training}
        if transformer:
            descriptors[mid]["registry"] = registry
    hub = make_hub(tmp_path, {"logreg": infos["logreg"]})
    hub.model_info.update({mid: {**info, "available": False, "unavailable_reason": "fixture offline weights"}
                           for mid, info in infos.items() if mid != "logreg"})
    hub.model_info["phobert_ens_ls_v2"] = {"available": False, "unavailable_reason": "unverified candidate"}
    config = tmp_path / "metrics.json"
    save(config, {"schema_version": 1, "common": {"ledger": ledger, "report": report, "predictions_meta": metadata}, "models": descriptors})
    return hub, config, tmp_path


def get_metrics(hub, config):
    with TestClient(create_app(hub=hub, metrics_config_path=config)) as client:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert client.get("/api/metrics").json() == response.json()
        return {item["model_id"]: item for item in response.json()["models"]}


def test_sealed_metrics_identity_and_availability_are_separate(metric_setup):
    hub, config, _ = metric_setup
    result = get_metrics(hub, config)
    for mid in ("logreg", "linear_svm", "phobert_weighted"):
        item = result[mid]
        assert item["metrics_status"] == "verified", item
        assert item["evidence"]["evaluation_id"] == "fixture-eval"
        assert item["evidence"]["model_version"] == hub.model_info[mid]["model_version"]
        assert item["evidence"]["decision_rule"] == {"type": "neutral_threshold", "tau": .51}
        assert item["evidence"]["split"] == "test"
        assert item["evidence"]["performance"]["macro_f1"] == .5
        assert item["evidence"]["source_sha256"]
    assert result["phobert_weighted"]["available"] is False
    assert result["phobert_ens_ls_v2"]["metrics_status"] == "unavailable"
    assert result["phobert_ens_ls_v2"]["evidence"] is None


@pytest.mark.parametrize("key,value", [("model_version", "other-version"), ("tau_neutral", .2),
    ("class_order", [2, 1, 0]), ("training_snapshot_id", "f" * 64), ("adjudication_sha256", "f" * 64),
    ("training_row_snapshot_sha256", "f" * 64), ("decision_probability_space", "calibrated")])
def test_incompatible_model_never_inherits_metrics(metric_setup, key, value):
    hub, config, _ = metric_setup
    hub.model_info["logreg"][key] = value
    result = get_metrics(hub, config)
    assert result["logreg"]["metrics_status"] == "unavailable"
    assert result["logreg"]["evidence"] is None
    assert result["phobert_weighted"]["metrics_status"] == "verified"


@pytest.mark.parametrize("filename", ["report.json", "ledger.json", "metadata.json", "training.json", "registry.json"])
def test_changed_sources_disable_matching_metrics(metric_setup, filename):
    hub, config, root = metric_setup
    (root / filename).write_text("{}", encoding="utf-8")
    result = get_metrics(hub, config)
    mid = "phobert_weighted" if filename == "registry.json" else "logreg"
    assert result[mid]["metrics_status"] == "unavailable"
    assert "digest mismatch" in result[mid]["reason"]


def test_missing_metrics_config_reports_reason_without_disabling_inference(metric_setup):
    hub, config, _ = metric_setup
    config.unlink()
    result = get_metrics(hub, config)
    assert result["logreg"]["metrics_status"] == "unavailable"
    assert hub.predict_one("fixture", "logreg", explain=False)["prediction"]["label_id"] == 0


def test_real_recorded_metrics_never_open_dataset_or_run_evaluation(monkeypatch):
    from src.eval import evaluate_test_lock
    from src.models import linear_baselines
    from src.data import dataset
    def forbidden(*args, **kwargs):
        pytest.fail("Serving must not train or evaluate raw test data")
    monkeypatch.setattr(evaluate_test_lock, "run_locked_test_evaluation", forbidden)
    monkeypatch.setattr(evaluate_test_lock, "load_test_split_strict", forbidden)
    monkeypatch.setattr(linear_baselines, "fit_candidate", forbidden)
    monkeypatch.setattr(dataset, "load_lecturer_splits", forbidden)
    original = Path.open
    def safe_open(path, *args, **kwargs):
        if path.name == "locked_test_snapshot.json" or ("data" in path.parts and any(s in path.parts for s in ("train", "dev", "test"))):
            pytest.fail(f"Serving read forbidden dataset: {path}")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", safe_open)
    ledger = Path("artifacts/eval/test_evaluation_ledger.json")
    before = ledger.read_bytes()
    with TestClient(create_app()) as client:
        models = {m["model_id"]: m for m in client.get("/metrics").json()["models"]}
        assert all(models[mid]["metrics_status"] == "verified" for mid in ("logreg", "linear_svm", "phobert_weighted")), models
    assert ledger.read_bytes() == before


def test_serving_fixture_preserves_all_evidence_and_reads_no_test_rows(metric_setup, monkeypatch):
    hub, config, root = metric_setup
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    from src.eval import evaluate_test_lock
    monkeypatch.setattr(evaluate_test_lock, "run_locked_test_evaluation", lambda **_: pytest.fail("No final evaluation during serving"))
    with TestClient(create_app(hub=hub, metrics_config_path=config)) as client:
        assert client.get("/metrics").status_code == 200
        assert client.post("/predict/batch", json={"texts": ["fixture", ""]}).status_code == 200
        assert client.post("/predict/batch/csv", files={"file": ("data.csv", b"text\nfixture\n")}).status_code == 200
    assert before == {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
