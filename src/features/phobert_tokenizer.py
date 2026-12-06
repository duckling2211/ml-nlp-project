"""Segmented PhoBERT encoding and train-only, provenance-bound length profiling.

No dataset loader is called here. Supply an approved T1.1 train snapshot so
profiling never needs to open dev/test files or silently apply adjudication.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import tempfile
from typing import Any
import unicodedata

import numpy as np

from src.features.normalizer import TextNormalizer, config_digest

DEFAULT_MODEL = "vinai/phobert-base-v2"
DEFAULT_REVISION = "86cd7fd4c148980922ac11a2cf5e257f2ba639e1"
DEFAULT_CANDIDATES = (32, 48, 64, 96, 128, 256)
ROW_KEYS = ("split", "idx", "sent", "sentiment", "topic")


class TokenizerResourceError(RuntimeError):
    """Required segmentation/tokenizer resources could not be loaded."""


def _positive_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


class PhoBERTTokenizer:
    """The explicit constructor supports injected test doubles; use from_pretrained in production."""

    def __init__(
        self, tokenizer: Any, segmenter: Callable[[str], str], *,
        model_max_length: int, max_length: int = 64,
        feature_config: Mapping | str | Path | None = None,
    ):
        if not _positive_integer(model_max_length) or not _positive_integer(max_length):
            raise ValueError("max lengths must be positive integers")
        if max_length > model_max_length:
            raise ValueError("max_length exceeds the supported model limit")
        if not callable(segmenter):
            raise TypeError("segmenter must be callable")
        self.tokenizer = tokenizer
        self.segmenter = segmenter
        self.model_max_length = model_max_length
        self.max_length = max_length
        self.normalizer = TextNormalizer(feature_config, policy="keep")
        self._resource_metadata = {"resource_kind": "injected", "model_name": None,
                                   "revision": None, "segmenter": "injected"}

    @classmethod
    def from_config(
        cls, config_path: str | Path | None = None, *,
        feature_config: Mapping | str | Path | None = None, local_files_only: bool = False,
    ) -> PhoBERTTokenizer:
        import yaml

        path = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "configs/phobert.yaml"
        with path.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, Mapping):
            raise ValueError("PhoBERT configuration must be a mapping")
        if config.get("word_segmenter") != "pyvi" or config.get("normalization_policy") != "keep":
            raise ValueError("The current PhoBERT contract requires pyvi segmentation and keep normalization")
        return cls.from_pretrained(
            model_name=config["model_name"], revision=config["tokenizer_revision"],
            max_length=config["max_length"], feature_config=feature_config,
            local_files_only=local_files_only,
        )

    @classmethod
    def from_pretrained(
        cls, *, model_name: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION,
        max_length: int = 64, feature_config: Mapping | str | Path | None = None,
        local_files_only: bool = False,
    ) -> PhoBERTTokenizer:
        if model_name != DEFAULT_MODEL or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Use vinai/phobert-base-v2 with an immutable 40-character commit revision")
        try:
            from pyvi import ViTokenizer
            from transformers import AutoConfig, AutoTokenizer

            config = AutoConfig.from_pretrained(model_name, revision=revision, local_files_only=local_files_only)
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, revision=revision, use_fast=False, local_files_only=local_files_only
            )
        except (ImportError, OSError, ValueError) as exc:
            raise TokenizerResourceError(
                "Install pyvi and transformers and cache the pinned PhoBERT tokenizer/config; "
                "allow resource download or supply a populated local cache. No fallback tokenizer was used."
            ) from exc
        if config.model_type != "roberta" or tokenizer.__class__.__name__ != "PhobertTokenizer":
            raise TokenizerResourceError("The pinned resources are not the expected PhoBERT/RoBERTa tokenizer")
        # RoBERTa non-padding positions start at pad_token_id+1 (258 - 1 - 1 = 256).
        supported = int(config.max_position_embeddings) - int(config.pad_token_id) - 1
        tokenizer_limit = tokenizer.model_max_length
        if isinstance(tokenizer_limit, int) and tokenizer_limit < 1_000_000:
            supported = min(supported, tokenizer_limit)
        instance = cls(tokenizer, ViTokenizer.tokenize, model_max_length=supported,
                       max_length=max_length, feature_config=feature_config)
        instance._resource_metadata = {
            "resource_kind": "pretrained", "model_name": model_name, "revision": revision,
            "segmenter": "pyvi.ViTokenizer", "pyvi_version": version("pyvi"),
            "transformers_version": version("transformers"),
            "tokenizer_class": type(tokenizer).__name__,
            "special_token_ids": {"bos": tokenizer.bos_token_id, "eos": tokenizer.eos_token_id,
                                  "pad": tokenizer.pad_token_id},
            "model_max_position_embeddings": int(config.max_position_embeddings),
        }
        return instance

    def segment(self, text: str) -> str:
        normalized = self.normalizer(text)
        if not normalized:
            return ""
        segmented = self.segmenter(normalized)
        if not isinstance(segmented, str):
            raise TokenizerResourceError("Word segmenter returned a non-string result")
        return segmented

    def encode_batch(
        self, texts: Iterable[str], *, padding: bool | str = "max_length",
        truncation: bool = True, max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> Any:
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of sentences, not one string")
        if not isinstance(truncation, bool):
            raise ValueError("truncation must be boolean")
        if padding not in (True, False, "longest", "max_length", "do_not_pad"):
            raise ValueError("Unsupported padding policy")
        limit = self.max_length if max_length is None else max_length
        minimum = self.tokenizer.num_special_tokens_to_add(pair=False)
        if not _positive_integer(limit) or not minimum <= limit <= self.model_max_length:
            raise ValueError("max_length must fit the supported model and its boundary tokens")
        segmented = [self.segment(text) for text in texts]
        if not segmented:
            raise ValueError("Encoding requires at least one sentence")
        options = {"padding": padding, "truncation": truncation,
                   "add_special_tokens": True, "return_attention_mask": True,
                   "return_token_type_ids": False}
        if truncation or padding == "max_length":
            options["max_length"] = limit
        if return_tensors is not None:
            options["return_tensors"] = return_tensors
        return self.tokenizer(segmented, **options)

    def metadata(self) -> dict:
        return {**deepcopy(self._resource_metadata), "model_max_length": self.model_max_length,
                "max_length": self.max_length, "normalization": self.normalizer.metadata()}


def train_snapshot_digest(rows: Iterable[Mapping]) -> str:
    """Order-sensitive identity/text/label digest, reproducible by the upstream snapshot exporter."""
    payload = [{key: row[key] for key in ROW_KEYS} for row in rows]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _validate_train_snapshot(rows: list[Mapping], provenance: Mapping) -> None:
    if not isinstance(provenance, Mapping) or provenance.get("approved") is not True:
        raise ValueError("An approved T1.1 train snapshot with provenance is required")
    if type(provenance.get("schema_version")) is not int or provenance["schema_version"] != 1 or provenance.get("split") != "train":
        raise ValueError("Only schema-version-1 train provenance is accepted")
    if not isinstance(provenance.get("approval_reference"), str) or not provenance["approval_reference"].strip():
        raise ValueError("Train provenance requires a nonempty upstream approval_reference")
    if not rows:
        raise ValueError("Cannot profile an empty train snapshot")
    indices = set()
    for row in rows:
        if not isinstance(row, Mapping) or any(key not in row for key in ROW_KEYS):
            raise ValueError(f"Each train row must contain {ROW_KEYS}")
        if row["split"] != "train" or type(row["topic"]) is not int or row["topic"] != 0:
            raise ValueError("Only topic-0 train rows can be profiled")
        idx = row["idx"]
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx in indices:
            raise ValueError("Original zero-based train idx must be unique non-negative integers")
        indices.add(idx)
        if type(row["sentiment"]) is not int or row["sentiment"] not in (0, 1, 2):
            raise ValueError("Train labels must be integers in [0,1,2]")
        if not isinstance(row["sent"], str) or unicodedata.normalize("NFC", row["sent"]) != row["sent"]:
            raise ValueError("Train source sentences must already be NFC strings")
    if not _positive_integer(provenance.get("row_count")) or provenance["row_count"] != len(rows) or provenance.get("snapshot_sha256") != train_snapshot_digest(rows):
        raise ValueError("Stale train snapshot: row count or ordered identity/text/label digest mismatch")
    hashes = provenance.get("source_sha256")
    if not isinstance(hashes, Mapping) or set(hashes) != {"sents.txt", "sentiments.txt", "topics.txt"}:
        raise ValueError("Train provenance must include SHA-256 hashes of all three source files")
    for value in [*hashes.values(), provenance.get("adjudication_sha256")]:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Source and adjudication digests must be SHA-256 hex values")


def profile_train_lengths(
    rows: Iterable[Mapping], provenance: Mapping, encoder: PhoBERTTokenizer, *,
    candidates: Iterable[int] = DEFAULT_CANDIDATES, target_coverage: float = 0.99,
    batch_size: int = 128,
) -> dict:
    """Compute evidence without truncation; invalid snapshots fail before tokenization."""
    rows = list(rows)
    _validate_train_snapshot(rows, provenance)
    if isinstance(target_coverage, bool) or not isinstance(target_coverage, (int, float)) or not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0,1]")
    if not _positive_integer(batch_size):
        raise ValueError("batch_size must be a positive integer")
    candidates = list(candidates)
    minimum = encoder.tokenizer.num_special_tokens_to_add(pair=False)
    if not candidates or any(not _positive_integer(c) or c < minimum for c in candidates):
        raise ValueError("Candidates must be positive integers accommodating boundary tokens")
    supported = sorted({c for c in candidates if c <= encoder.model_max_length} | {encoder.model_max_length})
    lengths = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        encoded = encoder.encode_batch([row["sent"] for row in batch], padding=False, truncation=False)
        ids = encoded["input_ids"]
        if len(ids) != len(batch) or any(len(seq) < minimum for seq in ids):
            raise ValueError("Tokenizer returned invalid batch lengths")
        lengths.extend(map(len, ids))
    values = np.asarray(lengths)
    rates = [{"max_length": c, "truncated_count": int((values > c).sum()),
              "truncation_rate": float((values > c).mean()),
              "coverage": float((values <= c).mean())} for c in supported]
    qualifying = [r["max_length"] for r in rates if r["coverage"] >= target_coverage]
    selected = qualifying[0] if qualifying else encoder.model_max_length
    settings = {"candidates": candidates, "target_coverage": target_coverage,
                "include_special_tokens": True, "padding": False, "truncation": False}
    return {
        "schema_version": 1, "split": "train", "sample_count": len(rows),
        "length_definition": "untruncated segmented PhoBERT BPE IDs including BOS/EOS",
        "percentiles": {f"P{p}": float(np.percentile(values, p, method="linear")) for p in (50, 90, 95, 99)},
        "maximum": int(values.max()),
        "histogram": {str(k): v for k, v in sorted(Counter(lengths).items())},
        "candidates": rates, "selected_max_length": selected,
        "selection_rule": "smallest supported candidate covering target fraction; otherwise supported maximum",
        "target_coverage": target_coverage, "coverage_target_met": bool(qualifying),
        "selected_truncation_rate": next(r["truncation_rate"] for r in rates if r["max_length"] == selected),
        "provenance": deepcopy(dict(provenance)), "tokenizer": encoder.metadata(),
        "profile_settings": settings, "profile_settings_sha256": config_digest(settings),
        "packages": {"numpy": np.__version__},
    }


def write_length_profile(profile: Mapping, output_path: str | Path) -> None:
    """Publish only real-resource measurements, using an atomic file replacement."""
    if profile.get("tokenizer", {}).get("resource_kind") != "pretrained":
        raise ValueError("Injected test resources cannot publish a measured PhoBERT profile")
    if profile.get("split") != "train" or profile.get("provenance", {}).get("approved") is not True:
        raise ValueError("Only approved train profiles can be published")
    payload = json.dumps(dict(profile), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output_path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        temporary.replace(output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
