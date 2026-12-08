"""T2.2 - Fine-tune vinai/phobert-base-v2 with CE, Weighted CE, and Focal Loss."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from src.data.feature_splits import load_feature_splits
from src.features.phobert_tokenizer import PhoBERTTokenizer
from src.models.losses import build_loss_fn

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = ROOT / "configs" / "base.yaml"
DEFAULT_PHOBERT_CONFIG = ROOT / "configs" / "phobert.yaml"
DEFAULT_ADJUDICATION = ROOT / "data" / "adjudication_log.json"
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "splits_manifest.json"
DEFAULT_LOG_CSV = ROOT / "artifacts" / "experiments" / "phobert_epoch_logs.csv"
DEFAULT_SUMMARY_JSON = ROOT / "artifacts" / "experiments" / "phobert_dev_summary.json"
DEFAULT_PROBS_NPZ = ROOT / "artifacts" / "predictions" / "phobert_dev_probs.npz"
DEFAULT_PROBS_META = ROOT / "artifacts" / "predictions" / "phobert_dev_probs.meta.json"
DEFAULT_CKPT_DIR = ROOT / "artifacts" / "checkpoints"

NUM_LABELS = 3


@dataclass(frozen=True)
class VariantSpec:
    variant_id: str
    loss_name: str
    gamma: float = 0.0
    use_alpha_in_focal: bool = False


DEFAULT_VARIANTS: tuple[VariantSpec, ...] = (
    VariantSpec(variant_id="ce", loss_name="ce"),
    VariantSpec(variant_id="weighted", loss_name="weighted"),
    VariantSpec(variant_id="focal_g1.5", loss_name="focal", gamma=1.5, use_alpha_in_focal=False),
    VariantSpec(variant_id="focal_g2.0", loss_name="focal", gamma=2.0, use_alpha_in_focal=False),
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"git_commit": commit, "working_tree_dirty": bool(status)}
    except Exception:
        return {"git_commit": "unknown", "working_tree_dirty": True}


def load_training_config(path: Path = DEFAULT_PHOBERT_CONFIG) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "model_name": "vinai/phobert-base-v2",
        "max_length": 48,
        "batch_size": 32,
        "eval_batch_size": 64,
        "epochs": 5,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.10,
        "max_grad_norm": 1.0,
        "patience": 2,
        "seed": 42,
    }
    aliases = {
        "lr": "learning_rate",
        "num_epochs": "epochs",
        "train_batch_size": "batch_size",
        "early_stopping_patience": "patience",
    }
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        top_level = {k: v for k, v in loaded.items() if not isinstance(v, dict)}
        training_cfg = loaded.get("training") if isinstance(loaded.get("training"), dict) else {}
        for section in (top_level, training_cfg):
            for k, v in section.items():
                target_key = aliases.get(k, k)
                defaults[target_key] = v
    return defaults


def load_train_dev_only(
    base_config: Path = DEFAULT_BASE_CONFIG,
    adjudication_log: Path = DEFAULT_ADJUDICATION,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load strictly Train and Dev splits (never Test) via T1.1/T1.2 provenance guards."""
    frames, provenance = load_feature_splits(
        config_path=base_config,
        splits=("train", "dev"),
        adjudication_log=adjudication_log,
        manifest_path=manifest_path,
    )
    if "test" in frames:
        raise AssertionError("Leakage violation: test split loaded in T2.2!")
    return frames["train"].copy(), frames["dev"].copy(), provenance


class SentimentTokenDataset(Dataset):
    def __init__(self, encodings: Any, labels: np.ndarray) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def compute_metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_pred = probs.argmax(axis=-1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec, rec, f1_cls, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "neg_f1": round(float(f1_cls[0]), 6),
        "neu_precision": round(float(prec[1]), 6),
        "neu_recall": round(float(rec[1]), 6),
        "neu_f1": round(float(f1_cls[1]), 6),
        "pos_f1": round(float(f1_cls[2]), 6),
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in loader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outputs = model(**inputs)
        loss = criterion(outputs.logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_examples += bs

        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(total_examples, 1)
    return avg_loss, np.vstack(all_probs), np.concatenate(all_labels)


def train_single_variant(
    variant: VariantSpec,
    cfg: dict[str, Any],
    train_ds: SentimentTokenDataset,
    dev_ds: SentimentTokenDataset,
    train_labels: np.ndarray,
    ckpt_root: Path,
    device: torch.device,
    local_files_only: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    seed = int(cfg["seed"])
    set_seed(seed)

    model_name = str(cfg["model_name"])
    revision = cfg.get("tokenizer_revision")
    batch_size = int(cfg["batch_size"])
    eval_batch_size = int(cfg["eval_batch_size"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["learning_rate"])
    weight_decay = float(cfg["weight_decay"])
    warmup_ratio = float(cfg["warmup_ratio"])
    max_grad_norm = float(cfg["max_grad_norm"])
    patience = int(cfg["patience"])

    criterion, class_weights = build_loss_fn(
        loss_name=variant.loss_name,
        train_labels=train_labels,
        num_classes=NUM_LABELS,
        gamma=variant.gamma,
        use_alpha_in_focal=variant.use_alpha_in_focal,
    )
    criterion = criterion.to(device)

    model_kwargs: dict[str, Any] = {"num_labels": NUM_LABELS, "local_files_only": local_files_only}
    if revision:
        model_kwargs["revision"] = revision
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **model_kwargs).to(device)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    train_eval_loader = DataLoader(train_ds, batch_size=eval_batch_size, shuffle=False)
    dev_loader = DataLoader(dev_ds, batch_size=eval_batch_size, shuffle=False)

    no_decay = ("bias", "LayerNorm.weight")
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    save_dir = ckpt_root / f"phobert_{variant.variant_id}"
    save_dir.mkdir(parents=True, exist_ok=True)

    best_dev_macro_f1 = -1.0
    best_epoch = 0
    best_dev_probs: np.ndarray | None = None
    best_summary: dict[str, Any] = {}
    epochs_without_improve = 0
    epoch_rows: list[dict[str, Any]] = []

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**inputs)
                loss = criterion(outputs.logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_batch_loss = running_loss / max(seen, 1)
        train_eval_loss, train_probs, y_train_eval = evaluate_model(
            model, train_eval_loader, criterion, device
        )
        dev_loss, dev_probs, y_dev_eval = evaluate_model(model, dev_loader, criterion, device)

        train_m = compute_metrics_dict(y_train_eval, train_probs)
        dev_m = compute_metrics_dict(y_dev_eval, dev_probs)
        current_lr = float(scheduler.get_last_lr()[0])

        row = {
            "variant_id": variant.variant_id,
            "loss_name": variant.loss_name,
            "gamma": variant.gamma,
            "epoch": epoch,
            "lr": round(current_lr, 8),
            "train_loss": round(train_eval_loss, 6),
            "train_batch_loss": round(train_batch_loss, 6),
            "dev_loss": round(dev_loss, 6),
            "train_accuracy": train_m["accuracy"],
            "dev_accuracy": dev_m["accuracy"],
            "train_macro_f1": train_m["macro_f1"],
            "dev_macro_f1": dev_m["macro_f1"],
            "train_neu_f1": train_m["neu_f1"],
            "dev_neu_precision": dev_m["neu_precision"],
            "dev_neu_recall": dev_m["neu_recall"],
            "dev_neu_f1": dev_m["neu_f1"],
            "dev_neg_f1": dev_m["neg_f1"],
            "dev_pos_f1": dev_m["pos_f1"],
        }
        epoch_rows.append(row)
        print(
            f"[{variant.variant_id} | ep {epoch}/{epochs}] "
            f"train_loss={train_eval_loss:.4f} dev_loss={dev_loss:.4f} | "
            f"train_macro_f1={train_m['macro_f1']:.4f} dev_macro_f1={dev_m['macro_f1']:.4f} "
            f"dev_neu_f1={dev_m['neu_f1']:.4f}"
        )

        if dev_m["macro_f1"] > best_dev_macro_f1:
            best_dev_macro_f1 = dev_m["macro_f1"]
            best_epoch = epoch
            best_dev_probs = dev_probs.copy()
            epochs_without_improve = 0

            model.save_pretrained(save_dir)
            best_summary = {
                **asdict(variant),
                "class_weights": class_weights,
                "best_epoch": best_epoch,
                "train_accuracy": train_m["accuracy"],
                "train_macro_f1": train_m["macro_f1"],
                "dev_loss": round(dev_loss, 6),
                "dev_accuracy": dev_m["accuracy"],
                "dev_macro_f1": dev_m["macro_f1"],
                "dev_neg_f1": dev_m["neg_f1"],
                "dev_neu_precision": dev_m["neu_precision"],
                "dev_neu_recall": dev_m["neu_recall"],
                "dev_neu_f1": dev_m["neu_f1"],
                "dev_pos_f1": dev_m["pos_f1"],
                "macro_f1_gap": round(train_m["macro_f1"] - dev_m["macro_f1"], 6),
                "checkpoint_dir": str(save_dir),
            }
            (save_dir / "checkpoint_meta.json").write_text(
                json.dumps(best_summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"[{variant.variant_id}] Early stopping at epoch {epoch} (best epoch={best_epoch}).")
                break

    assert best_dev_probs is not None
    return epoch_rows, best_summary, best_dev_probs


def parse_variants(raw: str | None) -> list[VariantSpec]:
    if not raw:
        return list(DEFAULT_VARIANTS)
    lookup = {v.variant_id: v for v in DEFAULT_VARIANTS}
    chosen: list[VariantSpec] = []
    for item in raw.split(","):
        key = item.strip()
        if key not in lookup:
            raise ValueError(f"Unknown variant '{key}'. Valid options: {list(lookup.keys())}")
        chosen.append(lookup[key])
    return chosen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T2.2 - Fine-tune PhoBERT-base-v2 across loss functions")
    ap.add_argument("--config", type=Path, default=DEFAULT_PHOBERT_CONFIG)
    ap.add_argument("--variants", type=str, default=None, help="Comma-separated: ce,weighted,focal_g1.5,focal_g2.0")
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs")
    ap.add_argument("--batch-size", type=int, default=None, help="Override batch_size")
    ap.add_argument("--local-files-only", action="store_true", help="Use cached Hugging Face files only")
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--log-csv", type=Path, default=DEFAULT_LOG_CSV)
    ap.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    ap.add_argument("--probs-npz", type=Path, default=DEFAULT_PROBS_NPZ)
    ap.add_argument("--probs-meta", type=Path, default=DEFAULT_PROBS_META)
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_training_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    variants = parse_variants(args.variants)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | model={cfg['model_name']} | max_length={cfg['max_length']}")

    train_df, dev_df, provenance = load_train_dev_only()
    y_train = train_df["sentiment"].to_numpy(dtype=np.int64)
    y_dev = dev_df["sentiment"].to_numpy(dtype=np.int64)

    # Reuse T1.2 PhoBERTTokenizer contract (pyvi segmentation + keep normalization + pinned revision)
    phobert_tok = PhoBERTTokenizer.from_config(args.config, local_files_only=args.local_files_only)
    train_enc = phobert_tok.encode_batch(train_df["sent"].tolist(), return_tensors="pt")
    dev_enc = phobert_tok.encode_batch(dev_df["sent"].tolist(), return_tensors="pt")

    train_ds = SentimentTokenDataset(train_enc, y_train)
    dev_ds = SentimentTokenDataset(dev_enc, y_dev)

    all_epoch_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    dev_probs_by_variant: dict[str, np.ndarray] = {}

    for variant in variants:
        rows, summary, best_probs = train_single_variant(
            variant=variant,
            cfg=cfg,
            train_ds=train_ds,
            dev_ds=dev_ds,
            train_labels=y_train,
            ckpt_root=args.ckpt_dir,
            device=device,
            local_files_only=args.local_files_only,
        )
        all_epoch_rows.extend(rows)
        summaries.append(summary)
        dev_probs_by_variant[variant.variant_id] = best_probs.astype(np.float32)

    focal_runs = [s for s in summaries if s["loss_name"] == "focal"]
    if focal_runs:
        best_focal = max(focal_runs, key=lambda s: s["dev_macro_f1"])
        focal_alias_dir = args.ckpt_dir / "phobert_focal"
        focal_alias_dir.mkdir(parents=True, exist_ok=True)
        (focal_alias_dir / "checkpoint_meta.json").write_text(
            json.dumps(best_focal, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    winner = max(summaries, key=lambda s: s["dev_macro_f1"])
    git_state = get_git_state()
    timestamp = datetime.now(timezone.utc).isoformat()

    args.log_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.log_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_epoch_rows)

    summary_payload = {
        "task": "T2.2",
        "generated_at_utc": timestamp,
        **git_state,
        "device": str(device),
        "config": cfg,
        "tokenizer_metadata": phobert_tok.metadata(),
        "split_provenance": provenance,
        "n_train": int(len(y_train)),
        "n_dev": int(len(y_dev)),
        "winner_variant": winner["variant_id"],
        "winner_dev_macro_f1": winner["dev_macro_f1"],
        "results": summaries,
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    args.probs_npz.parent.mkdir(parents=True, exist_ok=True)
    idx_dev = dev_df["idx"].to_numpy(dtype=np.int64)
    npz_arrays: dict[str, np.ndarray] = {
        "idx": idx_dev,
        "y_true": y_dev,
    }
    for vid, arr in dev_probs_by_variant.items():
        npz_arrays[f"probs_phobert_{vid.replace('.', '_')}"] = arr
    np.savez_compressed(args.probs_npz, **npz_arrays)

    probs_meta = {
        "task": "T2.2",
        "generated_at_utc": timestamp,
        **git_state,
        "model_name": cfg["model_name"],
        "tokenizer_revision": cfg.get("tokenizer_revision"),
        "max_length": int(phobert_tok.max_length),
        "seed": int(cfg["seed"]),
        "winner_variant": winner["variant_id"],
        "winner_dev_macro_f1": winner["dev_macro_f1"],
        "arrays": {k: list(v.shape) for k, v in npz_arrays.items()},
    }
    args.probs_meta.parent.mkdir(parents=True, exist_ok=True)
    args.probs_meta.write_text(json.dumps(probs_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone. Winner: {winner['variant_id']} (dev_macro_f1={winner['dev_macro_f1']:.6f})")
    print(f"Saved epoch logs -> {args.log_csv}")
    print(f"Saved summary    -> {args.summary_json}")
    print(f"Saved dev probs  -> {args.probs_npz} (+ {args.probs_meta})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
