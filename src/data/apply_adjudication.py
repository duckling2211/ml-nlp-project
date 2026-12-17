"""Validate approved source-row decisions before changing training labels."""

import hashlib
import json
from pathlib import Path
import unicodedata

import pandas as pd
from src.utils.config import resolve_path

# Exact user-approved duplicate decision from the original T1.1 log. This is
# a narrow legacy compatibility mapping, not approval of arbitrary reason text.
LEGACY_APPROVED_DECISION = "8dc45107e94d052340ba0f15dba784dbb080130ac77517d5c9d22de301713c52"


def decision_digest(item: dict) -> str:
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def validate_decision(item: dict, train_df: pd.DataFrame) -> None:
    idx = item.get("idx")
    prefix = f"Adjudication train idx={idx}"
    if item.get("split") != "train" or type(idx) is not int or idx < 0:
        raise ValueError(f"{prefix}: only original nonnegative train indices are permitted")
    matches = train_df[train_df["idx"] == idx]
    if len(matches) != 1 or matches.iloc[0]["topic"] != 0 or matches.iloc[0]["split"] != "train":
        raise ValueError(f"{prefix}: must identify exactly one topic-0 train row")
    row = matches.iloc[0]
    actual = hashlib.sha256(unicodedata.normalize("NFC", row["sent"]).encode()).hexdigest()
    if item.get("sent_sha256") != actual:
        raise ValueError(f"{prefix}: sentence hash mismatch (expected {actual})")
    if type(item.get("old_sentiment")) is not int or row["sentiment"] != item["old_sentiment"]:
        raise ValueError(f"{prefix}: old label does not match source row")
    if item.get("action") not in ("relabel", "drop"):
        raise ValueError(f"{prefix}: unsupported action")
    if item["action"] == "relabel" and (type(item.get("new_sentiment")) is not int or item["new_sentiment"] not in (0, 1, 2)):
        raise ValueError(f"{prefix}: invalid new label")
    if not isinstance(item.get("reason"), str) or not item["reason"].strip() or "Inspect exact sentence" in item["reason"]:
        raise ValueError(f"{prefix}: non-placeholder reasoning is required")
    approval = item.get("approval", {})
    approved = (isinstance(approval, dict) and approval.get("status") == "approved"
                and isinstance(approval.get("reference"), str) and approval["reference"].strip())
    if not approved and decision_digest(item) != LEGACY_APPROVED_DECISION:
        raise ValueError(f"{prefix}: explicit approval reference is required")


def apply_train_adjudication(train_df: pd.DataFrame, log_path: str | Path = "data/adjudication_log.json") -> tuple[pd.DataFrame, dict]:
    path = resolve_path(log_path)
    if not path.is_file():
        raise ValueError(f"Missing approved adjudication log: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") in ("blocked", "pending"):
        raise ValueError("Candidate adjudications are not approved for training")
    decisions = payload.get("decisions", [])
    seen = set()
    # Validate all entries against the original rows before applying any action.
    for item in decisions:
        validate_decision(item, train_df)
        if item["idx"] in seen:
            raise ValueError(f"Duplicate adjudication for train idx={item['idx']}")
        seen.add(item["idx"])
    df = train_df.copy()
    dropped, relabeled = [], 0
    for item in decisions:
        positions = df.index[df["idx"] == item["idx"]].tolist()
        if item["action"] == "drop":
            dropped.extend(positions)
        else:
            df.loc[positions, "sentiment"] = item["new_sentiment"]
            relabeled += 1
    df = df.drop(index=dropped).reset_index(drop=True)
    return df, {"applied": len(decisions), "relabeled": relabeled, "dropped": len(dropped),
                "post_adjudication_train_rows": len(df)}
