import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import ModelHub, _apply_neutral_threshold, create_app
from src.eval.evaluate_test_lock import apply_decision_rule
from src.eval.stats_eval import predict_with_threshold
from src.models.inference_contract import (neutral_predictions, temperature_probabilities,
    validate_checkpoint, sha256)


class FakeLinear:
    classes_ = np.array([0, 1, 2])

    def predict_proba(self, texts):
        return np.tile([.4, .45, .15], (len(texts), 1))


def no_explanation(*args, **kwargs):
    return {"status": "ok", "contributions": []}


@pytest.fixture
def contract(tmp_path):
    evidence = tmp_path / "evidence.json"
    evidence.write_text("fixture lineage")
    artifact = tmp_path / "model.joblib"
    artifact.write_text("fixture resource; injected loader")
    return {"family": "linear", "display_name": "fixture",
            "model_version": "fixture-v1", "training_snapshot_id": "a" * 64, "adjudication_sha256": "b" * 64,
            "class_order": [0, 1, 2], "tau_neutral": .51,
            "decision_probability_space": "original_model_probabilities", "calibration": None,
            "evidence_sha256": {"evidence.json": sha256(evidence)},
            "artifact_path": "model.joblib", "artifact_sha256": sha256(artifact)}


def make_hub(tmp_path, models, loaders=None):
    config = tmp_path / "inference.json"
    config.write_text(json.dumps({"schema_version": 1, "registry_version": "fixture", "models": models}))
    return ModelHub(config_path=config, root=tmp_path,
                    loaders=loaders or {"linear": lambda *_: FakeLinear()}, linear_explainer=no_explanation)


def test_serving_and_both_evaluators_share_frozen_decisions():
    probs = np.array([[.4, .45, .15], [.2, .51, .29], [.4, .2, .4]])
    expected = [0, 1, 0]
    assert [_apply_neutral_threshold(p, .51) for p in probs] == expected
    assert predict_with_threshold(probs, .51).tolist() == expected
    assert apply_decision_rule(probs, {"mode": "neutral_threshold", "tau_neutral": .51}).tolist() == expected
    rng = np.random.default_rng(42)
    random = rng.dirichlet([1, 1, 1], size=100)
    for tau in (0., .17, .51, .64, 1.):
        original = np.where(random[:, 1] >= tau, 1, np.where(random[:, 0] >= random[:, 2], 0, 2))
        np.testing.assert_array_equal(neutral_predictions(random, tau), original)


@pytest.mark.parametrize("probs", [[], [.4, .45, .15], [[.5, .5]], [[np.nan, 0, 1]],
                                      [[np.inf, 0, 0]], [[-.1, .6, .5]], [[.2, .2, .2]]])
def test_malformed_probabilities_rejected(probs):
    with pytest.raises(ValueError):
        neutral_predictions(probs, .51)


@pytest.mark.parametrize("tau", [None, "0.5", True, np.nan, np.inf, -.01, 1.01])
def test_invalid_threshold_rejected(tau):
    with pytest.raises(ValueError):
        neutral_predictions([[.4, .45, .15]], tau)


@pytest.mark.parametrize("temperature", [None, "2", True, np.nan, np.inf, 0, -1])
def test_invalid_calibration_rejected(temperature):
    with pytest.raises(ValueError):
        temperature_probabilities([[.4, .45, .15]], temperature)


def test_empty_checkpoint_is_unavailable_and_loader_never_called(tmp_path, contract):
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    spec = {**contract, "family": "transformer", "checkpoint_path": "checkpoint"}
    calls = []
    hub = make_hub(tmp_path, {"phobert_weighted": spec}, {"transformer": lambda *args: calls.append(args)})
    assert not calls
    assert not hub.model_info["phobert_weighted"]["available"]
    with TestClient(create_app(hub=hub)) as client:
        response = client.post("/api/predict", json={"text": "thầy dạy hay", "model_id": "phobert_weighted"})
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "model_unavailable"
        assert client.get("/api/models").json()["default_model"] is None


def test_complete_and_missing_local_weights(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="weights"):
        validate_checkpoint(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    assert validate_checkpoint(tmp_path) == [tmp_path / "model.safetensors"]
    (tmp_path / "model.safetensors").unlink()
    (tmp_path / "pytorch_model.bin").write_bytes(b"fixture")
    assert validate_checkpoint(tmp_path) == [tmp_path / "pytorch_model.bin"]


def test_shard_index_requires_every_nonempty_local_shard(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}))
    (tmp_path / "one.safetensors").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="two.safetensors"):
        validate_checkpoint(tmp_path)
    (tmp_path / "two.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="two.safetensors"):
        validate_checkpoint(tmp_path)
    (tmp_path / "two.safetensors").write_bytes(b"fixture")
    assert len(validate_checkpoint(tmp_path)) == 2
    index.write_text(json.dumps({"weight_map": {"a": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="invalid"):
        validate_checkpoint(tmp_path)


def test_calibrated_confidence_belongs_to_returned_label(tmp_path, contract):
    contract["calibration"] = {"version": "fixture-temperature-v1", "temperature": 2.,
                               "evidence_sha256": contract["evidence_sha256"]}
    hub = make_hub(tmp_path, {"logreg": contract})
    with TestClient(create_app(hub=hub)) as client:
        response = client.post("/api/predict", json={"text": "bình thường", "model_id": "logreg"})
    assert response.status_code == 200
    data = response.json()
    pred = data["prediction"]
    assert pred["label_id"] == 0
    assert pred["confidence"] == pred["uncertainty_probabilities"]["negative"]
    assert pred["confidence"] < pred["uncertainty_probabilities"]["neutral"]
    assert pred["decision_probabilities"] == dict(zip(("negative", "neutral", "positive"), (.4, .45, .15)))
    assert data["calibration_version"] == "fixture-temperature-v1"
    assert data["lineage"]["decision_probability_space"] == "original_model_probabilities"


def test_calibration_does_not_change_threshold_space(tmp_path, contract):
    class MostlyNeutral(FakeLinear):
        def predict_proba(self, texts):
            return np.tile([.2, .6, .2], (len(texts), 1))
    contract["tau_neutral"] = .55
    contract["calibration"] = {"version": "fixture-temp", "temperature": 2., "evidence_sha256": contract["evidence_sha256"]}
    hub = make_hub(tmp_path, {"logreg": contract}, {"linear": lambda *_: MostlyNeutral()})
    result = hub.predict_one("bình thường", "logreg", 2)
    assert result["prediction"]["label_id"] == 1
    assert result["prediction"]["uncertainty_probabilities"]["neutral"] < .55


@pytest.mark.parametrize("key,value", [("class_order", [2, 1, 0]), ("decision_probability_space", None),
    ("training_snapshot_id", ""), ("model_version", ""), ("evidence_sha256", {}),
    ("calibration", {"version": "unbound", "temperature": 2})])
def test_missing_or_incompatible_metadata_is_unavailable(tmp_path, contract, key, value):
    contract[key] = value
    hub = make_hub(tmp_path, {"logreg": contract})
    assert not hub.model_info["logreg"]["available"]
    assert hub.model_info["logreg"]["unavailable_reason"]


def test_changed_lineage_evidence_blocks_serving(tmp_path, contract):
    (tmp_path / "evidence.json").write_text("changed after freezing")
    hub = make_hub(tmp_path, {"logreg": contract})
    assert not hub.model_info["logreg"]["available"]
    assert "changed" in hub.model_info["logreg"]["unavailable_reason"]


def test_loader_failure_keeps_valid_alternative_available(tmp_path, contract):
    def loader(spec, root):
        if spec["model_version"] == "broken":
            raise RuntimeError("fixture deserialize failure")
        return FakeLinear()
    hub = make_hub(tmp_path, {"logreg": contract, "linear_svm": {**contract, "model_version": "broken"}}, {"linear": loader})
    with TestClient(create_app(hub=hub)) as client:
        assert client.post("/api/predict", json={"text": "hay", "model_id": "linear_svm"}).status_code == 503
        assert client.post("/api/predict", json={"text": "hay", "model_id": "logreg"}).status_code == 200
        assert client.get("/api/health").json()["available_models"] == ["logreg"]
        assert client.get("/api/models").json()["default_model"] == "logreg"


def test_bad_estimator_class_order_is_unavailable(tmp_path, contract):
    class WrongClasses(FakeLinear):
        classes_ = [2, 1, 0]
    hub = make_hub(tmp_path, {"logreg": contract}, {"linear": lambda *_: WrongClasses()})
    assert not hub.model_info["logreg"]["available"]


def test_bad_model_output_fails_clearly(tmp_path, contract):
    class BadOutput(FakeLinear):
        def predict_proba(self, texts):
            return np.array([[np.nan, .5, .5]])
    hub = make_hub(tmp_path, {"logreg": contract}, {"linear": lambda *_: BadOutput()})
    with TestClient(create_app(hub=hub)) as client:
        response = client.post("/api/predict", json={"text": "hay", "model_id": "logreg"})
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "invalid_model_output"
        assert client.post("/api/predict", json={"text": "   ", "model_id": "logreg"}).status_code == 422


def test_registry_wrapper_uses_frozen_tokenizer_and_local_only_loads(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from src.features.phobert_tokenizer import PhoBERTTokenizer
    from src.models.registry import SentimentPredictor

    captured = {}
    class Model:
        def to(self, device):
            pass
        def eval(self):
            pass
    def load_model(path, **kwargs):
        captured["model"] = kwargs
        return Model()
    def load_tokenizer(**kwargs):
        captured["tokenizer"] = kwargs
        return object()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(device=lambda value: value, cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=load_model)))
    monkeypatch.setattr(PhoBERTTokenizer, "from_pretrained", load_tokenizer)
    snapshot = {"model_name": "vinai/phobert-base-v2", "tokenizer_revision": "f" * 40,
                "max_length": 48, "word_segmenter": "pyvi", "normalization_policy": "keep",
                "source_config_path": "missing-mutable-source.yaml"}
    for name, value in (("manifest.json", {"checkpoint_path": str(tmp_path)}),
                        ("thresholds.json", {"mode": "neutral_threshold", "tau_neutral": .51}),
                        ("tokenizer_config.json", snapshot)):
        (tmp_path / name).write_text(json.dumps(value))
    SentimentPredictor(registry_dir=tmp_path, feature_config={"frozen": True})
    assert captured["model"]["local_files_only"] is True
    assert captured["tokenizer"] == {"model_name": snapshot["model_name"], "revision": "f" * 40,
                                     "max_length": 48, "feature_config": {"frozen": True}, "local_files_only": True}


def test_transformer_load_failure_does_not_retry_or_disable_linear(tmp_path, contract):
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    (directory / "config.json").write_text("{}")
    weight = directory / "model.safetensors"
    weight.write_bytes(b"fixture weights")
    registry = tmp_path / "registry"
    registry.mkdir()
    for name in ("manifest.json", "thresholds.json"):
        (registry / name).write_text("{}")
    (registry / "tokenizer_config.json").write_text(json.dumps({"tokenizer_revision": "f" * 40}))
    spec = {**contract, "family": "transformer", "checkpoint_path": "checkpoint", "registry_dir": "registry",
            "feature_config": {"frozen": True}, "artifact_sha256": sha256(weight)}
    calls = []
    def fail(*args):
        calls.append(args)
        raise OSError("pinned tokenizer missing from local cache")
    hub = make_hub(tmp_path, {"logreg": contract, "phobert_weighted": spec},
                   {"linear": lambda *_: FakeLinear(), "transformer": fail})
    assert len(calls) == 1
    assert not hub.model_info["phobert_weighted"]["available"]
    assert hub.model_info["logreg"]["available"]
    (registry / "tokenizer_config.json").unlink()
    calls.clear()
    hub = make_hub(tmp_path, {"phobert_weighted": spec}, {"transformer": fail})
    assert not calls
    assert "tokenizer_config.json" in hub.model_info["phobert_weighted"]["unavailable_reason"]


def test_missing_contract_file_degrades_without_startup_failure(tmp_path):
    hub = ModelHub(root=tmp_path, config_path=tmp_path / "missing.json")
    with TestClient(create_app(hub=hub)) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "degraded"
        assert health["initialization_error"]
        assert client.post("/api/predict", json={"text": "hay", "model_id": "logreg"}).status_code == 503
