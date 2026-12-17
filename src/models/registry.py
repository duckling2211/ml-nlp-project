"""Model registry packager and inference wrapper for UIT-VSFC sentiment models."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.eval.evaluate_test_lock import (
    LABEL_NAMES_EN,
    LABEL_NAMES_VI,
    _sha256_file,
    apply_decision_rule,
    find_t23_threshold_json,
    resolve_thresholds,
)


class SentimentPredictor:
    """Inference wrapper loading models/registry/v1.0.0/ for T4.1 web serving."""

    def __init__(
        self,
        registry_dir: str | Path = "models/registry/v1.0.0",
        ckpt_dir: str | Path | None = None,
        device: str | None = None,
        local_files_only: bool = True,
        feature_config: dict | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        from src.features.phobert_tokenizer import PhoBERTTokenizer

        self.registry_dir = Path(registry_dir)
        self.manifest = json.loads((self.registry_dir / "manifest.json").read_text(encoding="utf-8"))
        self.thresholds = json.loads((self.registry_dir / "thresholds.json").read_text(encoding="utf-8"))
        self.tok_cfg = json.loads((self.registry_dir / "tokenizer_config.json").read_text(encoding="utf-8"))

        resolved_ckpt = Path(ckpt_dir) if ckpt_dir is not None else Path(self.manifest["checkpoint_path"])
        if not resolved_ckpt.is_dir():
            raise FileNotFoundError(
                f"Model weights not found at {resolved_ckpt}. "
                "Download phobert_weighted from Google Drive or pass ckpt_dir=..."
            )

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.tok_cfg.get("word_segmenter") != "pyvi" or self.tok_cfg.get("normalization_policy") != "keep":
            raise ValueError("Unsupported frozen tokenizer segmentation/normalization")
        self.tokenizer = PhoBERTTokenizer.from_pretrained(
            model_name=self.tok_cfg["model_name"], revision=self.tok_cfg["tokenizer_revision"],
            max_length=self.tok_cfg["max_length"], feature_config=feature_config,
            local_files_only=local_files_only,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(resolved_ckpt), local_files_only=local_files_only
        )
        self.model.to(self.device)
        self.model.eval()

    def predict_probabilities(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        import torch

        if not texts:
            return np.empty((0, 3))
        probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer.encode_batch(texts[i : i + batch_size], return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())

        return np.vstack(probs_list)

    def predict(self, texts: list[str], batch_size: int = 32) -> list[dict[str, Any]]:
        probs = self.predict_probabilities(texts, batch_size)
        preds = apply_decision_rule(probs, self.thresholds)
        results: list[dict[str, Any]] = []
        for idx_row, (pred_id, p_vec) in enumerate(zip(preds.tolist(), probs.tolist())):
            results.append(
                {
                    "text": texts[idx_row],
                    "label_id": int(pred_id),
                    "label_en": LABEL_NAMES_EN[int(pred_id)],
                    "label_vi": LABEL_NAMES_VI[int(pred_id)],
                    "confidence": round(float(p_vec[int(pred_id)]), 6),
                    "probabilities": {
                        "negative": round(float(p_vec[0]), 6),
                        "neutral": round(float(p_vec[1]), 6),
                        "positive": round(float(p_vec[2]), 6),
                    },
                    "decision_mode": self.thresholds["mode"],
                }
            )
        return results


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def build_registry_bundle(
    *,
    registry_dir: Path = Path("models/registry/v1.0.0"),
    ckpt_dir: Path = Path("artifacts/checkpoints/phobert_weighted"),
    config_path: Path = Path("configs/phobert.yaml"),
    thresholds_path: Path | None = None,
    dev_summary_path: Path = Path("artifacts/experiments/phobert_dev_summary.json"),
    test_metrics_path: Path = Path("artifacts/eval/test_locked_metrics.json"),
    drive_backup_uri: str = "gdrive://MyDrive/uit_vsfc_checkpoints/phobert_weighted",
) -> Path:
    """Package versioned model metadata, thresholds, tokenizer contract, and inference wrapper."""
    resolved_thr = find_t23_threshold_json(thresholds_path)
    threshold_cfg = resolve_thresholds(resolved_thr)
    raw_yaml = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    dev_summary = (
        json.loads(dev_summary_path.read_text(encoding="utf-8")) if dev_summary_path.is_file() else {}
    )
    test_metrics = (
        json.loads(test_metrics_path.read_text(encoding="utf-8")) if test_metrics_path.is_file() else {}
    )

    registry_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_snapshot = {
        "model_name": raw_yaml.get("model_name", "vinai/phobert-base-v2"),
        "tokenizer_revision": raw_yaml.get("tokenizer_revision"),
        "word_segmenter": raw_yaml.get("word_segmenter", "pyvi"),
        "normalization_policy": raw_yaml.get("normalization_policy", "keep"),
        "max_length": int(raw_yaml.get("max_length", 48)),
        "source_config_path": config_path.as_posix(),
        "id2label": {"0": "negative", "1": "neutral", "2": "positive"},
        "label2id": {"negative": 0, "neutral": 1, "positive": 2},
    }

    thresholds_snapshot = {
        "mode": threshold_cfg["mode"],
        "tau_neutral": threshold_cfg.get("tau_neutral"),
        "multipliers": threshold_cfg.get("multipliers"),
        "source_file": threshold_cfg["source_file"],
    }

    metrics_snapshot = {
        "dataset": {
            "name": "UIT-VSFC (Topic 0: Lecturer)",
            "splits": {"train": 8166, "dev": 1151, "test": 2290},
            "imbalance_ratio": 27.27,
        },
        "validation_t22": {
            "winner_variant": dev_summary.get("winner_variant", "weighted"),
            "winner_dev_macro_f1": dev_summary.get("winner_dev_macro_f1"),
        },
        "locked_test_t31": {
            "phobert_weighted_argmax": test_metrics.get("phobert_weighted_argmax"),
            "phobert_weighted_tuned": test_metrics.get("phobert_weighted_tuned"),
            "mcnemar_argmax_vs_tuned": test_metrics.get("mcnemar_argmax_vs_tuned"),
        },
    }

    manifest = {
        "model_name": "uit-vsfc-lecturer-sentiment",
        "version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_sha(),
        "backbone": tokenizer_snapshot["model_name"],
        "variant_id": "phobert_weighted",
        "checkpoint_path": ckpt_dir.as_posix(),
        "external_weights_uri": drive_backup_uri,
        "safetensors_sha256": _sha256_file(ckpt_dir / "model.safetensors") or test_metrics.get("safetensors_sha256"),
        "files": [
            "manifest.json",
            "thresholds.json",
            "tokenizer_config.json",
            "metrics_snapshot.json",
            "predictor.py",
        ],
    }

    predictor_stub = (
        "from src.models.registry import SentimentPredictor\n\n"
        '__all__ = ["SentimentPredictor"]\n'
    )

    (registry_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (registry_dir / "thresholds.json").write_text(
        json.dumps(thresholds_snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (registry_dir / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (registry_dir / "metrics_snapshot.json").write_text(
        json.dumps(metrics_snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (registry_dir / "predictor.py").write_text(predictor_stub, encoding="utf-8")
    return registry_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Package T3.1 Model Registry v1.0.0")
    p.add_argument("--registry-dir", type=Path, default=Path("models/registry/v1.0.0"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("artifacts/checkpoints/phobert_weighted"))
    p.add_argument("--thresholds-json", type=Path, default=None)
    p.add_argument("--test-metrics", type=Path, default=Path("artifacts/eval/test_locked_metrics.json"))
    args = p.parse_args()

    out = build_registry_bundle(
        registry_dir=args.registry_dir,
        ckpt_dir=args.ckpt_dir,
        thresholds_path=args.thresholds_json,
        test_metrics_path=args.test_metrics,
    )
    print(f"Packaged model registry at {out.as_posix()}")


if __name__ == "__main__":
    main()
