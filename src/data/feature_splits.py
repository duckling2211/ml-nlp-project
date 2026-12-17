"""Split-selective adapter to the integrated T1.1 loader, with provenance checks."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml

from src.data.dataset import _read_lines, load_lecturer_splits, resolve_split_paths
from src.data.leakage_guard import normalize_key, sha256_file
from src.data.training_snapshot import training_identity
from src.features.phobert_tokenizer import train_snapshot_digest
from src.utils.config import load_config, resolve_path


def load_feature_splits(config_path="configs/base.yaml", *, splits=("train", "dev"),
                        adjudication_log="data/adjudication_log.json",
                        manifest_path="data/processed/splits_manifest.json"):
    """No test files are opened. Reuse T1.1 parsing with an explicit split override."""
    if not splits or len(set(splits)) != len(splits) or set(splits) - {"train", "dev"} or "train" not in splits:
        raise ValueError("Feature fitting accepts train, optionally dev, never test")
    config = deepcopy(load_config(config_path))
    if config["data"]["target_topic"] != 0 or config["seed"] != 42:
        raise ValueError("Expected topic=0 and seed=42")
    config["data"]["splits"] = list(splits)
    manifest = json.loads(resolve_path(manifest_path).read_text(encoding="utf-8"))
    log_path = resolve_path(adjudication_log)
    log = json.loads(log_path.read_text(encoding="utf-8"))
    data_dir = resolve_path(config["data"]["raw_dir"])
    hashes = {}
    for split in splits:
        hashes[split] = {p.name: sha256_file(p) for p in resolve_split_paths(data_dir, split)}
        if hashes[split] != manifest.get("raw_file_sha256", {}).get(split):
            raise ValueError(f"Stale manifest: source hashes differ for {split}")
    # The upstream loader honors config.data.splits; disable its all-split manifest writer.
    handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", encoding="utf-8", delete=False)
    tmp_cfg = handle.name
    try:
        yaml.safe_dump(config, handle)
        handle.close()
        frames = load_lecturer_splits(tmp_cfg, adjudication_log=log_path, write_manifest=False)
    finally:
        if not handle.closed:
            handle.close()
        if os.path.exists(tmp_cfg):
            os.unlink(tmp_cfg)
    for split, frame in frames.items():
        if len(frame) != manifest.get("final_lecturer_counts", {}).get(split):
            raise ValueError(f"Stale manifest: final {split} count differs")
        if frame["idx"].duplicated().any() or not frame["sentiment"].isin([0, 1, 2]).all():
            raise ValueError("Invalid row identities or labels")
    applied = 0
    raw_labels = _read_lines(resolve_split_paths(data_dir, "train")[1])
    for decision in log.get("decisions", []):
        if decision.get("split") != "train" or decision.get("action") != "relabel":
            raise ValueError("This snapshot requires a verified train relabel decision; unsupported actions need upstream validation")
        matches = frames["train"][frames["train"]["idx"] == decision["idx"]]
        if len(matches) != 1:
            raise ValueError("Adjudication decision does not identify exactly one topic-0 train row")
        row = matches.iloc[0]
        if int(raw_labels[decision["idx"]]) != decision.get("old_sentiment"):
            raise ValueError("Adjudication old label does not match the source row")
        if int(row.sentiment) != decision["new_sentiment"]:
            raise ValueError("Adjudication result differs from the approved label")
        text_hash = hashlib.sha256(row.sent.encode("utf-8")).hexdigest()
        if decision.get("sent_sha256") != text_hash or not decision.get("reason") or "Inspect exact sentence" in decision["reason"]:
            raise ValueError("Adjudication needs a verified sentence hash and non-placeholder reasoning")
        applied += 1
    if applied != manifest.get("adjudication_summary", {}).get("applied"):
        raise ValueError("Stale manifest: adjudication summary differs")
    # Same normalized train text must never retain conflicting labels.
    groups = frames["train"].assign(key=frames["train"]["sent"].map(normalize_key)).groupby("key")["sentiment"].nunique()
    if (groups > 1).any():
        raise ValueError("Unresolved contradictory labels in train")
    if "dev" in frames:
        overlap = set(frames["train"].sent.map(normalize_key)) & set(frames["dev"].sent.map(normalize_key))
        if overlap:
            raise ValueError("Train/dev text overlap must be resolved by the data owner")
    if any(item.get("overlap_unique_sentences", -1) != 0 for item in manifest.get("cross_split_leakage_audit", {}).values()) or len(manifest.get("cross_split_leakage_audit", {})) != 3:
        raise ValueError("Approved manifest must attest zero cross-split overlap")
    references = [item.get("approval", {}).get("reference", "user-confirmed positive duplicate adjudication")
                  for item in log.get("decisions", [])]
    approval_reference = "; ".join(dict.fromkeys(["T1.1 PR #1 merged", *references]))
    provenance = {"schema_version": 1, "approved": True, "approval_reference": approval_reference,
                  "adjudication_sha256": sha256_file(log_path), "manifest_sha256": sha256_file(resolve_path(manifest_path)),
                  "class_order": [0, 1, 2], "seed": 42, "splits": {}}
    for split, frame in frames.items():
        provenance["splits"][split] = {
            "schema_version": 1, "approved": True, "approval_reference": provenance["approval_reference"],
            "split": split, "row_count": len(frame), "snapshot_sha256": train_snapshot_digest(frame.to_dict("records")),
            "source_sha256": hashes[split], "adjudication_sha256": provenance["adjudication_sha256"],
        }
    provenance["training_snapshot_id"] = training_identity(
        provenance["splits"]["train"]["snapshot_sha256"], hashes["train"], provenance["adjudication_sha256"])
    provenance["parent_training_snapshot_id"] = log.get("parent_training_snapshot_id")
    return frames, provenance
