from copy import deepcopy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.experiments.run_ablations import nested_train_subsets, run_experiment
from src.features.phobert_tokenizer import train_snapshot_digest
from src.data.training_snapshot import training_identity
from src.models.linear_baselines import candidate_grid, selection_key
from tests.test_linear_baselines import identity_segmenter, linear_frames


def experiment_provenance(train, dev):
    digest = hashlib.sha256(b"fixture").hexdigest()
    output = {"approved": True, "seed": 42, "class_order": [0, 1, 2], "splits": {}}
    for name, frame in [("train", train), ("dev", dev)]:
        output["splits"][name] = {"schema_version": 1, "split": name, "approved": True,
            "approval_reference": "synthetic-test-only", "row_count": len(frame),
            "snapshot_sha256": train_snapshot_digest(frame.to_dict("records")),
            "source_sha256": {key: digest for key in ("sents.txt", "sentiments.txt", "topics.txt")},
            "adjudication_sha256": digest}
    tp = output["splits"]["train"]
    output["adjudication_sha256"] = digest
    output["training_snapshot_id"] = training_identity(tp["snapshot_sha256"], tp["source_sha256"], digest)
    return output


def small_config():
    return {"tfidf": {"ngram_range": [1, 3], "min_df": 2, "sublinear_tf": True},
            "logistic_regression": {"C_grid": [1.], "class_weight_grid": [None], "max_iter": 1000},
            "linear_svm": {"C_grid": [1.], "max_iter": 1000}}


def test_grid_and_tie_breaking_are_deterministic():
    grid = list(candidate_grid(small_config()))
    assert len(grid) == 12
    assert len({(p["family"], p["policy"], p["discourse"]) for p in grid}) == 12
    records = [{"params": p, "dev": {"macro_f1": .5}} for p in grid if p["family"] == "logreg"]
    assert sorted(records, key=selection_key)[0]["params"]["policy"] == "keep"
    assert sorted(records, key=selection_key)[0]["params"]["discourse"] is False


def test_nested_stratified_subsets_are_reproducible(linear_frames):
    train, _ = linear_frames
    subsets = list(nested_train_subsets(train))
    before = set()
    for _, frame in subsets:
        assert set(frame.sentiment) == {0, 1, 2}
        assert before <= set(frame.idx)
        before = set(frame.idx)
    assert set(subsets[-1][1].idx) == set(train.idx)
    assert [s.idx.tolist() for _, s in subsets] == [s.idx.tolist() for _, s in nested_train_subsets(train)]


def test_experiment_exports_only_train_fitted_models_and_valid_artifacts(tmp_path, linear_frames):
    train, dev = linear_frames
    report = run_experiment(train, dev, experiment_provenance(train, dev), small_config(),
                            output_root=tmp_path, segmenter=identity_segmenter, fractions=(.5, 1.), run_id="fixture")
    assert report["status"] == "complete"
    assert len(report["candidates"]) == 12
    for name in ["linear_dev_metrics.json", "ablation_matrix.csv", "linear_learning_curves.csv"]:
        assert (tmp_path / "artifacts/experiments" / name).is_file()
    with np.load(tmp_path / "artifacts/predictions/linear_dev_probs.npz") as data:
        assert set(data.files) == {"y_true", "idx", "probs_logreg", "probs_linear_svm"}
        assert data["idx"].tolist() == dev.idx.tolist()
    curves = pd.read_csv(tmp_path / "artifacts/experiments/linear_learning_curves.csv")
    assert (curves.train_size <= len(train)).all()
    assert set(curves.train_size) == {18, 36}


def test_invalid_provenance_prevents_experiment_publication(tmp_path, linear_frames):
    train, dev = linear_frames
    provenance = experiment_provenance(train, dev)
    provenance["splits"]["train"]["snapshot_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Stale train"):
        run_experiment(train, dev, provenance, small_config(), output_root=tmp_path)
    assert not (tmp_path / "artifacts").exists()
    train["split"] = "dev"
    with pytest.raises(ValueError, match="train"):
        run_experiment(train, dev, provenance, small_config(), output_root=tmp_path)


def test_failed_export_never_marks_experiment_complete(tmp_path, linear_frames, monkeypatch):
    import src.experiments.run_ablations as runner

    def fail(*args, **kwargs):
        raise OSError("simulated export failure")
    monkeypatch.setattr(runner, "export_models", fail)
    train, dev = linear_frames
    grid = [p for p in candidate_grid(small_config()) if p["policy"] == "keep" and p["discourse"] is False]
    with pytest.raises(OSError, match="export failure"):
        runner.run_experiment(train, dev, experiment_provenance(train, dev), small_config(),
                              output_root=tmp_path, segmenter=identity_segmenter, grid=grid, fractions=(1.,))
    report = json.loads((tmp_path / "artifacts/experiments/linear_dev_metrics.json").read_text())
    assert report["status"] == "running"


def test_missing_training_identity_prevents_publication(tmp_path, linear_frames):
    train, dev = linear_frames
    provenance = experiment_provenance(train, dev)
    del provenance["training_snapshot_id"]
    with pytest.raises(ValueError, match="snapshot identity"):
        run_experiment(train, dev, provenance, small_config(), output_root=tmp_path)
    assert not (tmp_path / "artifacts").exists()
