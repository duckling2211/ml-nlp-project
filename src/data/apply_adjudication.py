import json
from pathlib import Path
import pandas as pd
from src.utils.config import resolve_path


def apply_train_adjudication(
    train_df: pd.DataFrame,
    log_path: str | Path = "data/adjudication_log.json",
) -> tuple[pd.DataFrame, dict]:
    path = resolve_path(log_path)
    if not path.exists():
        return train_df.copy(), {"applied": 0, "dropped": 0, "relabeled": 0}

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    df = train_df.copy()
    relabeled = 0
    drop_indices: list[int] = []

    for item in payload.get("decisions", []):
        if item.get("split") != "train":
            raise ValueError("Adjudication is only permitted on the 'train' split.")
        raw_idx = int(item["idx"])
        matches = df.index[df["idx"] == raw_idx].tolist()
        if not matches:
            continue

        row_pos = matches[0]
        action = item["action"]
        if action == "relabel":
            df.loc[row_pos, "sentiment"] = int(item["new_sentiment"])
            relabeled += 1
        elif action == "drop":
            drop_indices.append(row_pos)
        else:
            raise ValueError(f"Unsupported adjudication action: {action}")

    if drop_indices:
        df = df.drop(index=drop_indices).reset_index(drop=True)

    summary = {
        "applied": relabeled + len(drop_indices),
        "relabeled": relabeled,
        "dropped": len(drop_indices),
        "post_adjudication_train_rows": len(df),
    }
    return df, summary