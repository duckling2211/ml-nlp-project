"""Unit & leakage-prevention tests for T2.2 PhoBERT losses and training pipeline."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models import train_phobert as tp
from src.models.losses import (
    MultiClassFocalLoss,
    build_loss_fn,
    compute_balanced_class_weights,
)


def test_balanced_class_weights_match_exact_formula():
    labels = [0] * 2908 + [1] * 186 + [2] * 5072
    weights = compute_balanced_class_weights(labels, num_classes=3)
    expected = torch.tensor([8166 / (3 * 2908), 8166 / (3 * 186), 8166 / (3 * 5072)])
    assert torch.allclose(weights, expected, atol=1e-5)


def test_focal_loss_gamma_zero_matches_cross_entropy():
    torch.manual_seed(42)
    logits = torch.randn(16, 3, requires_grad=True)
    targets = torch.randint(0, 3, (16,))
    fl_zero = MultiClassFocalLoss(gamma=0.0)(logits, targets)
    ce = F.cross_entropy(logits, targets)
    assert torch.allclose(fl_zero, ce, atol=1e-6)


def test_focal_loss_downweights_confident_predictions_and_backprops():
    logits = torch.tensor([[8.0, -2.0, -2.0], [0.2, 0.1, -0.1]], requires_grad=True)
    targets = torch.tensor([0, 1])

    ce_vals = F.cross_entropy(logits, targets, reduction="none")
    fl_vals = MultiClassFocalLoss(gamma=2.0, reduction="none")(logits, targets)

    assert (fl_vals[0] / ce_vals[0]) < (fl_vals[1] / ce_vals[1])
    fl_vals.mean().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_build_loss_fn_variants():
    y_train = np.array([0, 0, 1, 2, 2, 2])
    ce_fn, ce_w = build_loss_fn("ce", y_train)
    w_fn, w_w = build_loss_fn("weighted", y_train)
    f_fn, f_w = build_loss_fn("focal", y_train, gamma=1.5)

    assert ce_w is None
    assert len(w_w) == 3 and w_w[1] > w_w[0] > w_w[2]
    assert f_w is None
    assert isinstance(f_fn, MultiClassFocalLoss)
    assert f_fn.gamma == 1.5


def test_train_pipeline_never_loads_test_split():
    src = inspect.getsource(tp.load_train_dev_only)
    assert 'splits=("train", "dev")' in src
    assert "test" not in inspect.getsource(tp.main)


def test_parse_variants_validation():
    parsed = tp.parse_variants("ce,focal_g1.5")
    assert [v.variant_id for v in parsed] == ["ce", "focal_g1.5"]
    with pytest.raises(ValueError):
        tp.parse_variants("ce,invalid_loss")


def test_load_training_config_reads_nested_training_section(tmp_path):
    cfg_file = tmp_path / "phobert.yaml"
    cfg_file.write_text(
        "model_name: vinai/phobert-base-v2\n"
        "max_length: 48\n"
        "training:\n"
        "  epochs: 5\n"
        "  batch_size: 16\n"
        "  lr: 3.0e-5\n"
        "  early_stopping_patience: 1\n",
        encoding="utf-8",
    )
    cfg = tp.load_training_config(cfg_file)
    assert cfg["epochs"] == 5
    assert cfg["batch_size"] == 16
    assert cfg["learning_rate"] == pytest.approx(3e-5)
    assert cfg["patience"] == 1


def test_dev_npz_matches_t21_schema_keys():
    src = inspect.getsource(tp.main)
    assert '"idx": idx_dev' in src
    assert '"y_true": y_dev' in src
    assert '"y_dev"' not in src
    assert '"probs_phobert":' not in src
