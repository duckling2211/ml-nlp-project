from __future__ import annotations

import json
import numpy as np
import pytest

from src.eval.evaluate_test_lock import (
    TestLockError,
    apply_decision_rule,
    compute_classification_metrics,
    load_test_split_strict,
    mcnemar_comparison,
    resolve_thresholds,
)
from src.models.registry import build_registry_bundle


def test_load_test_split_blocks_without_lock_flag():
    with pytest.raises(TestLockError, match="--confirm-test-lock"):
        load_test_split_strict(confirm_test_lock=False)


def test_resolve_thresholds_and_decision_rule(tmp_path):
    thr_file = tmp_path / "t23_thresholds.json"
    thr_file.write_text(json.dumps({"tau_neutral": 0.35}), encoding="utf-8")

    cfg = resolve_thresholds(thr_file)
    assert cfg["mode"] == "neutral_threshold"
    assert cfg["tau_neutral"] == pytest.approx(0.35)

    probs = np.array(
        [
            [0.25, 0.36, 0.39],  # p_neu >= 0.35 -> 1 (overrides p_pos=0.39)
            [0.26, 0.34, 0.40],  # p_neu < 0.35 -> 2 (pos > neg)
            [0.55, 0.20, 0.25],  # p_neu < 0.35 -> 0 (neg > pos)
        ],
        dtype=np.float32,
    )
    preds = apply_decision_rule(probs, cfg)
    assert preds.tolist() == [1, 2, 0]


def test_metrics_and_mcnemar():
    y_true = np.array([0, 1, 2, 1, 2, 0], dtype=np.int64)
    pred_a = np.array([0, 2, 2, 2, 2, 0], dtype=np.int64)  # misses both neutral
    pred_b = np.array([0, 1, 2, 1, 2, 0], dtype=np.int64)  # catches both neutral

    m = compute_classification_metrics(y_true, pred_b)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["per_class"]["neutral"]["support"] == 2

    mc = mcnemar_comparison(y_true, pred_a, pred_b)
    assert mc["baseline_wrong_candidate_right"] == 2
    assert mc["baseline_right_candidate_wrong"] == 0
    assert mc["discordant_pairs"] == 2


def test_build_registry_bundle_creates_complete_schema(tmp_path):
    thr_file = tmp_path / "thresholds.json"
    thr_file.write_text(json.dumps({"tau_neutral": 0.32}), encoding="utf-8")

    test_metrics_file = tmp_path / "test_locked_metrics.json"
    test_metrics_file.write_text(
        json.dumps(
            {
                "phobert_weighted_argmax": {"accuracy": 0.95, "macro_f1": 0.82},
                "phobert_weighted_tuned": {"accuracy": 0.952, "macro_f1": 0.84},
                "mcnemar_argmax_vs_tuned": {"exact_two_sided_p_value": 0.04},
            }
        ),
        encoding="utf-8",
    )

    reg_dir = tmp_path / "registry" / "v1.0.0"
    out = build_registry_bundle(
        registry_dir=reg_dir,
        ckpt_dir=tmp_path / "missing_weights_ok_for_metadata",
        thresholds_path=thr_file,
        test_metrics_path=test_metrics_file,
    )

    for fname in ("manifest.json", "thresholds.json", "tokenizer_config.json", "metrics_snapshot.json", "predictor.py"):
        assert (out / fname).is_file(), f"Missing {fname}"

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "1.0.0"
    assert manifest["variant_id"] == "phobert_weighted"
