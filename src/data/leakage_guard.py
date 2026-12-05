import hashlib
from pathlib import Path
import re
import unicodedata
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_key(text: str) -> str:
    s = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", s.strip().lower())


def audit_cross_split_leakage(dfs: dict[str, pd.DataFrame]) -> dict[str, dict]:
    keys_by_split = {
        sp: set(df["sent"].map(normalize_key)) for sp, df in dfs.items()
    }
    report: dict[str, dict] = {}
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        overlap = sorted(keys_by_split[a] & keys_by_split[b])
        report[f"{a}_vs_{b}"] = {
            "overlap_unique_sentences": len(overlap),
            "sample_overlaps": overlap[:10],
        }
    return report