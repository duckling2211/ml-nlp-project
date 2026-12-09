"""T2.2 - Loss functions for imbalanced 3-class sentiment classification."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_balanced_class_weights(
    labels: Sequence[int] | np.ndarray,
    num_classes: int = 3,
) -> torch.Tensor:
    """Compute inverse-frequency balanced weights w_c = N / (C * n_c) from train labels only."""
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("labels must be a non-empty 1D sequence.")
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"All {num_classes} classes must appear in train labels; got counts={counts.tolist()}.")
    weights = len(y) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be non-negative, got {gamma}")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unsupported reduction: {reduction}")
        self.gamma = float(gamma)
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.detach().clone().float())
        else:
            self.alpha: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)

        targets_idx = targets.view(-1, 1)
        log_pt = log_probs.gather(dim=-1, index=targets_idx).squeeze(-1)
        pt = probs.gather(dim=-1, index=targets_idx).squeeze(-1)

        focal_factor = (1.0 - pt).clamp(min=0.0).pow(self.gamma)
        loss = -focal_factor * log_pt

        if self.alpha is not None:
            alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype).gather(0, targets)
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss_fn(
    loss_name: str,
    train_labels: Sequence[int] | np.ndarray,
    num_classes: int = 3,
    gamma: float = 2.0,
    use_alpha_in_focal: bool = False,
) -> tuple[nn.Module, list[float] | None]:
    """Instantiate loss criterion strictly from training-set class statistics."""
    key = loss_name.strip().lower()
    if key == "ce":
        return nn.CrossEntropyLoss(), None

    weights = compute_balanced_class_weights(train_labels, num_classes=num_classes)
    if key == "weighted":
        return nn.CrossEntropyLoss(weight=weights), [round(float(w), 6) for w in weights]

    if key == "focal":
        alpha = weights if use_alpha_in_focal else None
        alpha_list = [round(float(w), 6) for w in weights] if use_alpha_in_focal else None
        return MultiClassFocalLoss(gamma=gamma, alpha=alpha), alpha_list

    raise ValueError(f"Unknown loss_name '{loss_name}'. Expected one of: 'ce', 'weighted', 'focal'.")
