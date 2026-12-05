from datetime import datetime, timezone
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd

from src.data.apply_adjudication import apply_train_adjudication
from src.data.leakage_guard import audit_cross_split_leakage, sha256_file
from src.utils.config import load_config, resolve_path

STANDARD_FILES = ("sents.txt", "sentiments.txt", "topics.txt")
FLAT_FILES = {
    "train": ("sents_a802b5.txt", "sentiments_1.txt", "topics_1.txt"),
    "dev": ("sents.txt", "sentiments_36857f.txt", "topics_470830.txt"),
    "test": ("sents_1.txt", "sentiments.txt", "topics.txt"),
}


def _read_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [line.rstrip("\r\n") for line in f]


def _parse_int_labels(lines: list[str], split: str, name: str) -> list[int]:
    out = []
    for i, raw in enumerate(lines):
        val = raw.strip()
        if not re.fullmatch(r"\d+", val):
            raise ValueError(f"Invalid label in {split}/{name} line {i + 1}: {raw!r}")
        out.append(int(val))
    return out


def resolve_split_paths(data_dir: Path, split: str) -> tuple[Path, Path, Path]:
    nested = tuple(data_dir / split / fname for fname in STANDARD_FILES)
    if all(p.is_file() for p in nested):
        return nested
    flat = tuple(data_dir / fname for fname in FLAT_FILES[split])
    if all(p.is_file() for p in flat):
        return flat
    raise FileNotFoundError(f"Missing UIT-VSFC files for split '{split}' in {data_dir}")


def load_lecturer_splits(
    config_path: str | Path = "configs/base.yaml",
    adjudication_log: str | Path = "data/adjudication_log.json",
    write_manifest: bool = True,
) -> dict[str, pd.DataFrame]:
    cfg = load_config(config_path)
    data_dir = resolve_path(cfg["data"]["raw_dir"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    target_topic = int(cfg["data"]["target_topic"])
    splits: list[str] = cfg["data"]["splits"]

    dfs: dict[str, pd.DataFrame] = {}
    file_hashes: dict[str, dict[str, str]] = {}
    raw_lecturer_counts: dict[str, int] = {}

    for split in splits:
        sent_p, label_p, topic_p = resolve_split_paths(data_dir, split)
        file_hashes[split] = {
            sent_p.name: sha256_file(sent_p),
            label_p.name: sha256_file(label_p),
            topic_p.name: sha256_file(topic_p),
        }

        sents = [unicodedata.normalize("NFC", s) for s in _read_lines(sent_p)]
        sentiments = _parse_int_labels(_read_lines(label_p), split, label_p.name)
        topics = _parse_int_labels(_read_lines(topic_p), split, topic_p.name)

        if not (len(sents) == len(sentiments) == len(topics)):
            raise ValueError(f"Line count mismatch in split '{split}'")

        df = pd.DataFrame(
            {
                "split": split,
                "idx": range(len(sents)),
                "sent": sents,
                "sentiment": sentiments,
                "topic": topics,
            }
        )
        df = df[df["topic"] == target_topic].reset_index(drop=True)
        raw_lecturer_counts[split] = len(df)
        dfs[split] = df

    dfs["train"], adj_summary = apply_train_adjudication(
        dfs["train"], log_path=adjudication_log
    )

    if write_manifest:
        processed_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": cfg["seed"],
            "target_topic": target_topic,
            "raw_file_sha256": file_hashes,
            "raw_lecturer_counts": raw_lecturer_counts,
            "final_lecturer_counts": {sp: len(df) for sp, df in dfs.items()},
            "adjudication_summary": adj_summary,
            "cross_split_leakage_audit": audit_cross_split_leakage(dfs),
        }
        manifest_path = processed_dir / "splits_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

    return dfs


if __name__ == "__main__":
    splits_data = load_lecturer_splits()
    for name, frame in splits_data.items():
        print(f"{name}: {len(frame)} rows | sentiment dist = {frame['sentiment'].value_counts().to_dict()}")