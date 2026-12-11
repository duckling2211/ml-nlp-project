from copy import deepcopy
import importlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.eval.plot_diagnostics import (load_locked_predictions, plot_locked_test_diagnostics,
                                       plot_training_diagnostics, read_epoch_logs)
from src.features.normalizer import config_digest, load_feature_config
from src.features.phobert_tokenizer import train_snapshot_digest


@pytest.fixture
def training_inputs(tmp_path):
    linear = pd.DataFrame([{"model": "logreg", "run_id": "synthetic-linear", "train_size": size, "status": "ok",
                           "train_accuracy": .9, "dev_accuracy": .8, "train_macro_f1": .8, "dev_macro_f1": .7} for size in [10, 30]])
    epoch = pd.DataFrame([{"model": "phobert", "run_id": "synthetic-phobert", "loss_variant": "ce", "epoch": i,
                          "best_epoch": 2, "stopped_early": True,
                          "train_loss": .8 / i, "dev_loss": .9 / i, "train_accuracy": .7 + i * .05,
                          "dev_accuracy": .65 + i * .05, "train_macro_f1": .6 + i * .05,
                          "dev_macro_f1": .55 + i * .05} for i in [1, 2, 3]])
    lp, ep = tmp_path / "linear.csv", tmp_path / "epoch.csv"
    linear.to_csv(lp, index=False)
    epoch.to_csv(ep, index=False)
    return lp, ep


@pytest.fixture
def locked_inputs(tmp_path):
    rows = [{"split": "test", "idx": i * 3, "sent": text, "sentiment": label, "topic": 0}
            for i, (text, label) in enumerate([("không tốt", 0), ("bình thường nhưng hơi nhanh", 1), ("rất hay", 2), ("8/10", 2)])]
    model_ids = {name: f"synthetic:{name}:v1" for name in ("logreg", "linear_svm", "phobert")}
    digest = train_snapshot_digest(rows)
    metadata = {"schema_version": 1, "locked": True, "split": "test", "evaluation_id": "SYNTHETIC-TEST-ONLY",
                "class_order": [0, 1, 2], "snapshot_sha256": digest,
                "feature_config_sha256": config_digest(load_feature_config()),
                "models": {name: {"model_id": mid, "decision_rule": {"type": "argmax"}}
                           for name, mid in model_ids.items()}}
    snapshot = {"schema_version": 1, "approved": True, "split": "test", "evaluation_id": metadata["evaluation_id"],
                "snapshot_sha256": digest, "model_ids": model_ids, "rows": rows}
    pp, mp, sp = tmp_path / "test.npz", tmp_path / "test.meta.json", tmp_path / "snapshot.json"
    arrays = {"idx": np.array([r["idx"] for r in rows]), "y_true": np.array([r["sentiment"] for r in rows])}
    for name in model_ids:
        arrays[f"preds_{name}"] = np.array([0, 2, 2, 0])
    np.savez_compressed(pp, **arrays)
    mp.write_text(json.dumps(metadata))
    sp.write_text(json.dumps(snapshot))
    return pp, mp, sp


def test_distinct_axes_metrics_and_best_epoch(training_inputs, tmp_path):
    lp, ep = training_inputs
    figure, summary = plot_training_diagnostics(linear_path=lp, epoch_path=ep,
        output=tmp_path / "curves.png", summary_output=tmp_path / "summary.json")
    assert {ax.get_xlabel() for ax in figure.axes} >= {"Train samples", "Epoch"}
    assert summary["training"][1]["best_epoch"] == 2
    assert summary["training"][1]["stopped_early"] is True
    assert (tmp_path / "curves.png").stat().st_size > 1000
    assert summary["training"][0]["latest"]["macro_f1"]["train_minus_dev"] == pytest.approx(.1)
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_training_only_without_test_artifacts_and_missing_metrics(training_inputs, tmp_path):
    lp, _ = training_inputs
    frame = pd.read_csv(lp).drop(columns=["dev_macro_f1"])
    frame.to_csv(lp, index=False)
    figure, summary = plot_training_diagnostics(linear_path=lp, output=tmp_path / "curves.png", summary_output=tmp_path / "summary.json")
    assert summary["missing_inputs"] == ["phobert_epoch_logs"]
    assert summary["training"][0]["latest"]["macro_f1"]["status"] == "missing"
    assert not (tmp_path / "test_error_cases.json").exists()
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_bad_epoch_schema_and_best_epoch_rejected(training_inputs):
    _, ep = training_inputs
    frame = pd.read_csv(ep)
    frame["best_epoch"] = 99
    frame.to_csv(ep, index=False)
    with pytest.raises(ValueError, match="Best epoch"):
        read_epoch_logs(ep)
    frame.drop(columns="epoch").to_csv(ep, index=False)
    with pytest.raises(ValueError, match="Epoch logs"):
        read_epoch_logs(ep)


def test_saved_test_errors_confusion_and_stable_representatives(locked_inputs, tmp_path):
    figure, summary = plot_locked_test_diagnostics(*locked_inputs, output_dir=tmp_path)
    assert summary["models"]["logreg"]["confusion_matrix"] == [[1, 0, 0], [0, 0, 1], [1, 0, 1]]
    assert summary["models"]["logreg"]["neutral_errors"] == 1
    assert summary["models"]["logreg"]["representative_indices"] == {"1->2": [3], "2->0": [9]}
    errors = json.loads((tmp_path / "artifacts/error_analysis/test_error_cases.json").read_text(encoding="utf-8"))["errors"]
    assert len(errors) == 6
    assert errors[0]["idx"] == 3
    assert {"has_contrast", "has_diminisher"} <= set(errors[0]["tags"])
    assert errors[0]["probabilities"] is None
    import matplotlib.pyplot as plt
    plt.close(figure)


@pytest.mark.parametrize("mutation", ["shuffle", "duplicate", "missing_pred", "bad_class", "unlocked", "model_version", "provenance", "rule", "feature_version"])
def test_invalid_locked_bundle_fails_before_output(locked_inputs, tmp_path, mutation):
    pp, mp, sp = locked_inputs
    with np.load(pp) as z:
        arrays = {k: z[k] for k in z.files}
    metadata = json.loads(mp.read_text())
    if mutation == "shuffle":
        arrays["idx"] = arrays["idx"][::-1]
    elif mutation == "duplicate":
        arrays["idx"][1] = arrays["idx"][0]
    elif mutation == "missing_pred":
        arrays.pop("preds_phobert")
    elif mutation == "bad_class":
        arrays["preds_logreg"][0] = 3
    elif mutation == "unlocked":
        metadata["locked"] = False
    elif mutation == "model_version":
        metadata["models"]["logreg"]["model_id"] = "different-version"
    elif mutation == "provenance":
        metadata["snapshot_sha256"] = "0" * 64
    elif mutation == "rule":
        metadata["models"]["phobert"]["decision_rule"] = {}
    else:
        metadata["feature_config_sha256"] = "different-version"
    np.savez_compressed(pp, **arrays)
    mp.write_text(json.dumps(metadata))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        plot_locked_test_diagnostics(pp, mp, sp, output_dir=out)
    assert not out.exists()


def test_probabilities_must_reproduce_frozen_predictions(locked_inputs):
    pp, mp, sp = locked_inputs
    with np.load(pp) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["probs_logreg"] = np.tile([.2, .3, .5], (4, 1))
    np.savez_compressed(pp, **arrays)
    with pytest.raises(ValueError, match="disagree"):
        load_locked_predictions(pp, mp, sp)


def test_saved_neutral_threshold_is_validated_without_retuning(locked_inputs):
    pp, mp, sp = locked_inputs
    with np.load(pp) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["probs_logreg"] = np.array([[.7, .2, .1], [.2, .4, .4], [.1, .2, .7], [.6, .1, .3]])
    arrays["preds_logreg"] = np.array([0, 1, 2, 0])
    metadata = json.loads(mp.read_text())
    metadata["models"]["logreg"]["decision_rule"] = {"type": "neutral_threshold", "tau": .3}
    np.savez_compressed(pp, **arrays)
    mp.write_text(json.dumps(metadata))
    loaded, meta, _, _ = load_locked_predictions(pp, mp, sp)
    assert loaded["preds_logreg"].tolist() == [0, 1, 2, 0]
    assert meta["models"]["logreg"]["decision_rule"]["tau"] == .3


def test_zero_support_class_normalizes_to_zero(locked_inputs, tmp_path):
    pp, mp, sp = locked_inputs
    snapshot = json.loads(sp.read_text())
    snapshot["rows"][1]["sentiment"] = 0
    digest = train_snapshot_digest(snapshot["rows"])
    snapshot["snapshot_sha256"] = digest
    metadata = json.loads(mp.read_text())
    metadata["snapshot_sha256"] = digest
    with np.load(pp) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["y_true"][1] = 0
    np.savez_compressed(pp, **arrays)
    mp.write_text(json.dumps(metadata))
    sp.write_text(json.dumps(snapshot))
    figure, summary = plot_locked_test_diagnostics(pp, mp, sp, output_dir=tmp_path)
    assert summary["models"]["logreg"]["zero_support_classes"] == [1]
    assert summary["models"]["logreg"]["row_normalized"][1] == [0, 0, 0]
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_diagnostics_do_not_import_or_call_training_or_inference(locked_inputs, tmp_path, monkeypatch):
    import src.models.linear_baselines as baselines

    def forbidden(*args, **kwargs):
        raise AssertionError("Diagnostic execution must be artifact-only")
    for name in ("fit_candidate", "build_model", "ordered_probabilities"):
        monkeypatch.setattr(baselines, name, forbidden)
    figure, _ = plot_locked_test_diagnostics(*locked_inputs, output_dir=tmp_path)
    import matplotlib.pyplot as plt
    plt.close(figure)


def test_native_t22_logs_preserve_variants_best_epochs_and_source():
    frame = read_epoch_logs('artifacts/experiments/phobert_epoch_logs.csv')
    assert len(frame) == 20
    assert frame.loss_variant.nunique() == 4
    assert frame.run_id.nunique() == 1
    assert frame.groupby('loss_variant').best_epoch.first().to_dict() == {
        'ce': 3., 'weighted': 4., 'focal_g1.5': 5., 'focal_g2.0': 4.}
    assert 'summary_path' in frame.attrs
    assert 'stopped_early' not in frame  # Reaching epoch budget does not prove a stopping cause.


def test_native_t22_rejects_mismatched_summary(tmp_path):
    source = Path('artifacts/experiments/phobert_dev_summary.json')
    summary = json.loads(source.read_text())
    summary['results'][0]['best_epoch'] = 1
    target = tmp_path / 'summary.json'
    target.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='Best epoch'):
        read_epoch_logs('artifacts/experiments/phobert_epoch_logs.csv', target)


def test_comparisons_use_champion_variant_and_selected_epoch(locked_inputs, tmp_path):
    pp, mp, sp = locked_inputs
    meta, snapshot = json.loads(mp.read_text()), json.loads(sp.read_text())
    meta['models']['phobert']['model_id'] = 'phobert_weighted:fixture'
    snapshot['model_ids']['phobert'] = 'phobert_weighted:fixture'
    mp.write_text(json.dumps(meta)); sp.write_text(json.dumps(snapshot))
    training = {'inputs': [], 'training': [
        {'model': 'phobert', 'run_id': 'fixture', 'loss_variant': 'ce',
         'latest': {'accuracy': {'train': .99, 'dev': .9}}},
        {'model': 'phobert', 'run_id': 'fixture', 'loss_variant': 'weighted', 'best_epoch': 4,
         'latest': {'accuracy': {'train': .99, 'dev': .8}},
         'selected_epoch_metrics': {'accuracy': {'train': .95, 'dev': .9}}}]}
    path = tmp_path / 'training.json'; path.write_text(json.dumps(training))
    fig, summary = plot_locked_test_diagnostics(pp, mp, sp, output_dir=tmp_path,
                                                training_summary_path=path)
    comparisons = summary['recorded_comparisons']
    assert len(comparisons) == 1
    assert comparisons[0]['loss_variant'] == 'weighted'
    assert comparisons[0]['best_epoch'] == 4 and comparisons[0]['train'] == .95
    import matplotlib.pyplot as plt
    plt.close(fig)
