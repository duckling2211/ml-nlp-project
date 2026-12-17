"""Kiểm thử T2.3: ngưỡng tau_neutral, ROC, bootstrap và kiểm định bắt cặp."""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.eval import stats_eval as se


def _probs_from_logits(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@pytest.fixture
def data():
    """Dữ liệu giả lệch lớp như dev (≈35% / 3% / 62%), mô hình hay bỏ sót Trung tính."""
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], [400, 40, 700])
    logits = rng.normal(0, 1, (len(y), 3))
    logits[np.arange(len(y)), y] += 2.0
    logits[:, 1] -= 1.5  # xác suất Trung tính bị đánh giá thấp
    return y, _probs_from_logits(logits)


# ------------------------------------------------------------------ chỉ số

def test_macro_f1_matches_sklearn(data):
    y, p = data
    pred = np.random.default_rng(1).integers(0, 3, len(y))
    assert se.macro_f1(y, pred) == pytest.approx(f1_score(y, pred, average="macro"))


def test_macro_f1_missing_class_counts_as_zero():
    y = np.array([0, 0, 2, 2, 1])
    pred = np.array([0, 0, 2, 2, 0])
    want = f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
    assert se.macro_f1(y, pred) == pytest.approx(want)


# ------------------------------------------------------------------ ngưỡng

def test_threshold_extremes():
    p = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.2, 0.5, 0.3]])
    assert se.predict_with_threshold(p, 1.0).tolist() == [0, 2, 2]  # không bao giờ Trung tính
    assert se.predict_with_threshold(p, 0.0).tolist() == [1, 1, 1]   # luôn Trung tính
    assert se.predict_with_threshold(p, 0.25).tolist() == [1, 2, 1]
    with pytest.raises(ValueError, match="threshold"):
        se.predict_with_threshold(p, 1.01)


def test_threshold_equals_argmax_when_tau_is_half():
    # Với 3 lớp, P(trung tính) >= 0.5 luôn là lớp lớn nhất -> khớp argmax ở những dòng đó
    p = np.array([[0.2, 0.55, 0.25], [0.45, 0.1, 0.45]])
    assert se.predict_with_threshold(p, 0.5)[0] == 1


def test_tuning_improves_underpredicted_neutral(data):
    y, p = data
    res = se.tune_neutral_threshold(y, p)
    assert res["macro_f1"] >= res["argmax_macro_f1"]
    assert res["macro_f1"] > res["argmax_macro_f1"] + 0.01
    assert 0 < res["tau_neutral"] < 0.5
    assert len(res["grid"]) == len(res["grid_macro_f1"])


def test_tuning_tie_break_prefers_largest_tau():
    y = np.array([0, 2])
    p = np.array([[0.9, 0.05, 0.05], [0.05, 0.05, 0.9]])
    res = se.tune_neutral_threshold(y, p, grid=[0.1, 0.5, 0.9])
    assert res["best_grid_tau"] == 0.9


def test_tuning_keeps_argmax_when_threshold_is_not_better():
    # argmax đúng hết; không ngưỡng nào hơn được -> giữ argmax
    y = np.array([0, 1, 2])
    p = np.array([[0.5, 0.3, 0.2], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]])
    res = se.tune_neutral_threshold(y, p, grid=[0.9])
    assert res["tau_neutral"] is None
    assert res["macro_f1"] == res["argmax_macro_f1"] == 1.0
    assert se.predict_tuned(p, res["tau_neutral"]).tolist() == [0, 1, 2]


def test_tuned_is_never_worse_than_argmax(data):
    y, p = data
    for scale in (0.3, 1.0, 3.0):
        q = _probs_from_logits(np.log(p) * scale)
        res = se.tune_neutral_threshold(y, q)
        assert res["macro_f1"] >= res["argmax_macro_f1"]
        assert se.macro_f1(y, se.predict_tuned(q, res["tau_neutral"])) == pytest.approx(res["macro_f1"])


# ------------------------------------------------------------------ ROC

def test_roc_perfect_and_json_serializable():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.eye(3)[y] * 0.9 + 0.1 / 3
    roc = se.roc_ovr(y, p)
    assert roc["macro_auc"] == pytest.approx(1.0)
    for c in roc["classes"].values():
        assert c["fpr"][0] == 0 and c["tpr"][-1] == 1
        assert len(c["fpr"]) == len(c["tpr"]) == len(c["thresholds"])
    json.dumps(roc)  # không có inf/nan


# ------------------------------------------------------------------ bootstrap

def test_stratified_bootstrap_keeps_class_counts(data):
    y, _ = data
    for idx in se.stratified_bootstrap_indices(y, 20, seed=3):
        assert np.bincount(y[idx], minlength=3).tolist() == np.bincount(y, minlength=3).tolist()


def test_bootstrap_ci_contains_point_and_is_deterministic(data):
    y, p = data
    pred = se.predict_argmax(p)
    a = se.bootstrap_ci(y, pred, n_boot=200, seed=42)
    b = se.bootstrap_ci(y, pred, n_boot=200, seed=42)
    assert a == b
    for v in a.values():
        assert v["low"] <= v["point"] <= v["high"]
    assert a["macro_f1"]["high"] - a["macro_f1"]["low"] < 0.2


def test_paired_test_identical_models(data):
    y, p = data
    pred = se.predict_argmax(p)
    r = se.paired_bootstrap_test(y, pred, pred, n_boot=100)
    assert r["macro_f1_diff"] == 0 and r["p_value"] == 1.0 and not r["significant"]
    m = se.mcnemar_test(y, pred, pred)
    assert m["p_value"] == 1.0 and not m["significant"]


def test_paired_test_detects_clearly_better_model(data):
    y, p = data
    good = se.predict_argmax(p)
    bad = good.copy()
    flip = np.random.default_rng(5).random(len(y)) < 0.3
    bad[flip] = (bad[flip] + 1) % 3
    r = se.paired_bootstrap_test(y, good, bad, n_boot=300)
    assert r["macro_f1_diff"] > 0 and r["significant"] and r["ci_low"] > 0
    assert se.mcnemar_test(y, good, bad)["significant"]


# ------------------------------------------------------------------ đầu vào và chạy

def _save(path, y, **probs):
    np.savez(path, y_true=y, idx=np.arange(len(y)), **{f"probs_{k}": v for k, v in probs.items()})


@pytest.mark.parametrize("bad", [
    lambda p: p[:, :2],                 # thiếu cột
    lambda p: p * 2,                    # tổng khác 1
    lambda p: np.where(p > 0.5, np.nan, p),
])
def test_load_rejects_invalid_probs(tmp_path, data, bad):
    y, p = data
    _save(tmp_path / "x.npz", y, m=bad(p))
    with pytest.raises(ValueError):
        se.load_probs([tmp_path / "x.npz"])


def test_load_rejects_mismatched_files(tmp_path, data):
    y, p = data
    _save(tmp_path / "a.npz", y, a=p)
    _save(tmp_path / "b.npz", y[::-1].copy(), b=p)
    with pytest.raises(ValueError, match="không khớp"):
        se.load_probs([tmp_path / "a.npz", tmp_path / "b.npz"])


def test_run_end_to_end(tmp_path, data):
    y, p = data
    noisy = _probs_from_logits(np.log(p) + np.random.default_rng(9).normal(0, 1.5, p.shape))
    _save(tmp_path / "a.npz", y, good=p)
    _save(tmp_path / "b.npz", y, noisy=noisy)
    rep = se.run([tmp_path / "a.npz", tmp_path / "b.npz"], tmp_path / "out", n_boot=100)

    assert set(rep["models"]) == {"good", "noisy"}
    assert len(rep["pairwise_tests"]) == 1
    roc = json.loads((tmp_path / "out" / "dev_roc_curves.json").read_text(encoding="utf-8"))
    assert set(roc["models"]) == {"good", "noisy"}
    thr = json.loads((tmp_path / "out" / "thresholds.json").read_text(encoding="utf-8"))
    for name in ("good", "noisy"):
        tau = rep["models"][name]["threshold"]["tau_neutral"]
        assert thr[name] == {"tau_neutral": tau, "decision_rule": se.decision_rule(tau)}


def test_decision_rule_matches_t32_schema():
    assert se.decision_rule(None) == {"type": "argmax"}
    rule = se.decision_rule(np.float64(0.17))
    assert rule == {"type": "neutral_threshold", "tau": 0.17} and type(rule["tau"]) is float


def test_settings_follow_team_eval_config():
    cfg = se.load_eval_settings()
    assert cfg["grid"][0] == 0.05 and cfg["grid"][-1] == 0.95 and len(cfg["grid"]) == 91
    assert np.allclose(np.diff(cfg["grid"]), 0.01)
    assert (cfg["n_boot"], cfg["ci_alpha"], cfg["alpha"], cfg["seed"]) == (1000, 0.05, 0.05, 42)


def test_settings_reject_unsupported(tmp_path):
    bad = tmp_path / "eval.yaml"
    bad.write_text("threshold_tuning: {target_class: 0, search_min: 0.1, search_max: 0.9, search_step: 0.1}\n"
                   "bootstrap: {n_resamples: 10, confidence_level: 0.9, significance_alpha: 0.1}\n",
                   encoding="utf-8")
    with pytest.raises(ValueError, match="Trung tính"):
        se.load_eval_settings(bad)


def test_cli_uses_config_grid(tmp_path, data):
    y, p = data
    _save(tmp_path / "a.npz", y, good=p)
    cfg = tmp_path / "eval.yaml"
    cfg.write_text("threshold_tuning: {target_class: 1, search_min: 0.2, search_max: 0.4, search_step: 0.1}\n"
                   "bootstrap: {n_resamples: 20, confidence_level: 0.9, significance_alpha: 0.1, stratified: true}\n",
                   encoding="utf-8")
    assert se.main([str(tmp_path / "a.npz"), "--out-dir", str(tmp_path / "out"), "--config", str(cfg)]) == 0
    rep = json.loads((tmp_path / "out" / "dev_stats_report.json").read_text(encoding="utf-8"))
    assert rep["models"]["good"]["threshold"]["grid"] == [0.2, 0.3, 0.4]
    assert (rep["n_boot"], rep["confidence_level"], rep["alpha"]) == (20, 0.9, 0.1)


def test_plots_render_from_run_outputs(tmp_path, data):
    from src.eval import plot_t23

    y, p = data
    _save(tmp_path / "a.npz", y, good=p)
    se.run([tmp_path / "a.npz"], tmp_path / "eval", n_boot=20)
    assert plot_t23.main(["--eval-dir", str(tmp_path / "eval"), "--fig-dir", str(tmp_path / "fig")]) == 0
    for name in ("roc_ovr_dev.png", "neutral_threshold_dev.png"):
        assert (tmp_path / "fig" / name).read_bytes().startswith(b"\x89PNG")


def test_plot_model_selection_keeps_fixed_order_and_limit():
    from src.eval import plot_t23

    six = ["logreg", "linear_svm", "phobert_ce", "phobert_weighted", "phobert_focal_g1_5", "phobert_focal_g2_0"]
    assert plot_t23.select_models(six) == ["logreg", "linear_svm", "phobert_weighted"]
    assert plot_t23.select_models(["good"]) == ["good"]  # không có mô hình mặc định -> vẽ tất cả
    with pytest.raises(ValueError):
        plot_t23.select_models(six, wanted=six)


def test_plot_cli_rejects_unknown_model(tmp_path, data):
    from src.eval import plot_t23

    y, p = data
    _save(tmp_path / "a.npz", y, good=p)
    se.run([tmp_path / "a.npz"], tmp_path / "eval", n_boot=20)
    with pytest.raises(SystemExit):
        plot_t23.main(["--eval-dir", str(tmp_path / "eval"), "--fig-dir", str(tmp_path / "fig"),
                       "--models", "good,goood"])
