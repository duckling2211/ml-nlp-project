from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.data.feature_splits import load_feature_splits
from src.features.normalizer import canonical_text
from src.features.tfidf_vectorizer import VietnameseTfidf
from src.models.linear_baselines import calibration_folds, export_models, fit_candidate, ordered_probabilities


def identity_segmenter(text):
    return text


@pytest.fixture
def linear_frames():
    words = {0: "không tốt", 1: "bình thường", 2: "rất hay"}
    def make(split, n):
        return pd.DataFrame([{"split": split, "idx": 100 * c + i, "sent": f"{words[c]} {split}mẫu{c}_{i}",
                              "sentiment": c, "topic": 0} for c in range(3) for i in range(n)])
    return make("train", 12), make("dev", 3)


@pytest.mark.parametrize("family", ["logreg", "linear_svm"])
def test_train_only_vocabulary_probabilities_and_round_trip(tmp_path, linear_frames, family):
    train, dev = linear_frames
    dev["sent"] += " devonlysentinel"
    params = {"family": family, "C": 1., "class_weight": None if family == "logreg" else "balanced",
              "policy": "keep", "discourse": True, "max_iter": 1000}
    model, record = fit_candidate(train, dev, params, segmenter=identity_segmenter)
    pipelines = [model] if family == "logreg" else [c.estimator for c in model.calibrated_classifiers_]
    for pipeline in pipelines:
        assert "devonlysentinel" not in pipeline.named_steps["features"].vectorizer_.vocabulary_
    probs = ordered_probabilities(model, dev.sent.tolist())
    assert probs.shape == (9, 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert record["converged"]
    arrays = export_models({family: model}, dev, {"test": True}, tmp_path / "models", tmp_path / "dev.npz")
    np.testing.assert_allclose(arrays[f"probs_{family}"], probs)
    assert arrays["idx"].tolist() == dev.idx.tolist()


def test_sparse_feature_names_and_marker_order():
    texts = ["không hay 8/10", "không hay 7h30", "khá rõ nhưng hay", "khá rõ nhưng hay"]
    features = VietnameseTfidf(policy="normalize", segmenter=identity_segmenter).fit(texts)
    matrix = features.transform(texts)
    assert matrix.format == "csr"
    assert len(features.get_feature_names_out()) == matrix.shape[1]
    assert features.get_feature_names_out()[-3:].tolist() == ["discourse::has_negation", "discourse::has_contrast", "discourse::has_diminisher"]
    np.testing.assert_array_equal(matrix[:, -3:].toarray(), [[1, 0, 0], [1, 0, 0], [0, 1, 1], [0, 1, 1]])


def test_group_calibration_and_fold_local_vocabularies(linear_frames):
    train, dev = linear_frames
    duplicate = train.iloc[[0]].copy()
    duplicate["idx"] = 999
    train = pd.concat([train, duplicate], ignore_index=True)
    folds = calibration_folds(train.sent.tolist(), train.sentiment.to_numpy())
    groups = train.sent.map(canonical_text).to_numpy()
    for fit, heldout in folds:
        assert not set(groups[fit]) & set(groups[heldout])
    params = {"family": "linear_svm", "C": 1., "policy": "keep", "discourse": False}
    model, _ = fit_candidate(train, dev, params, segmenter=identity_segmenter)
    for (fit, heldout), calibrated in zip(folds, model.calibrated_classifiers_):
        heldout_only = set(" ".join(train.iloc[heldout].sent).split()) - set(" ".join(train.iloc[fit].sent).split())
        vocabulary = calibrated.estimator.named_steps["features"].vectorizer_.vocabulary_
        assert not heldout_only & vocabulary.keys()


def test_calibration_does_not_fall_back_to_dev_labels():
    with pytest.raises(ValueError, match="independent"):
        calibration_folds(["bad", "bad", "neutral", "neutral", "good", "good"], [0, 0, 1, 1, 2, 2])


def test_heldout_split_cannot_be_training_input(linear_frames):
    train, dev = linear_frames
    train["split"] = "test"
    with pytest.raises(ValueError, match="train"):
        fit_candidate(train, dev, {"family": "logreg", "C": 1., "policy": "keep", "discourse": False})


def test_real_split_adapter_never_opens_test(monkeypatch):
    from pathlib import Path

    original = Path.open
    def guard(path, *args, **kwargs):
        if "test" in path.parts and "data" in path.parts:
            raise AssertionError("Test examples must not be opened by feature fitting")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guard)
    frames, provenance = load_feature_splits()
    assert set(frames) == {"train", "dev"}
    assert provenance["splits"]["train"]["row_count"] == 8166
    with pytest.raises(ValueError, match="never test"):
        load_feature_splits(splits=("train", "test"))


def test_adapter_rejects_stale_hashes_and_bad_adjudication(tmp_path):
    import json
    from pathlib import Path

    manifest = json.loads(Path("data/processed/splits_manifest.json").read_text())
    manifest["raw_file_sha256"]["train"]["sents.txt"] = "0" * 64
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Stale manifest"):
        load_feature_splits(manifest_path=path)
    log = json.loads(Path("data/adjudication_log.json").read_text())
    log["decisions"][0]["idx"] = 11292
    path = tmp_path / "adjudication.json"
    path.write_text(json.dumps(log))
    with pytest.raises(ValueError, match="exactly one"):
        load_feature_splits(adjudication_log=path)
