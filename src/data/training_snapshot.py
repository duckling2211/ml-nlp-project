"""Train-only, content-addressed snapshot lineage and candidate audit."""

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

from src.data.apply_adjudication import apply_train_adjudication, validate_decision, decision_digest, LEGACY_APPROVED_DECISION
from src.features.phobert_tokenizer import train_snapshot_digest


def training_identity(row_digest, source_hashes, adjudication_digest):
    payload = {"row_digest": row_digest, "source_sha256": source_hashes,
               "adjudication_sha256": adjudication_digest}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def snapshot_metadata(rows, source_hashes, adjudication_digest, *, approved, parent=None):
    row_digest = train_snapshot_digest(rows)
    return {"schema_version": 1, "split": "train", "approved": approved,
            "status": "approved" if approved else "blocked", "row_count": len(rows),
            "snapshot_sha256": row_digest, "source_sha256": source_hashes,
            "adjudication_sha256": adjudication_digest,
            "training_snapshot_id": training_identity(row_digest, source_hashes, adjudication_digest),
            "parent_training_snapshot_id": parent}


def audit_candidate(train_df, source_hashes, approved_log, candidate_log):
    """Return candidate evidence without approving or changing any training data."""
    approved_log, candidate_log = Path(approved_log), Path(candidate_log)
    current, _ = apply_train_adjudication(train_df, approved_log)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    parent = snapshot_metadata(current.to_dict("records"), source_hashes, digest(approved_log), approved=True)
    payload = json.loads(candidate_log.read_text(encoding="utf-8"))
    preview = train_df.copy()
    issues = []
    for item in payload.get("decisions", []):
        idx = item.get("idx")
        row = train_df[train_df.idx == idx]
        approval = item.get("approval", {})
        approval_verified = (decision_digest(item) == LEGACY_APPROVED_DECISION or
            (isinstance(approval, dict) and approval.get("status") == "approved" and
             isinstance(approval.get("reference"), str) and bool(approval["reference"].strip())))
        evidence = {"idx": idx, "submitted_sent_sha256": item.get("sent_sha256"),
                    "approval_verified": approval_verified}
        if len(row) == 1:
            evidence["expected_sent_sha256"] = hashlib.sha256(unicodedata.normalize("NFC", row.iloc[0].sent).encode()).hexdigest()
        try:
            validate_decision(item, train_df)
        except ValueError as exc:
            evidence["error"] = str(exc)
            issues.append(evidence)
        # Preview is identity evidence only. It is never returned as an approved frame.
        if len(row) == 1 and item.get("action") == "relabel" and type(item.get("new_sentiment")) is int and item["new_sentiment"] in (0, 1, 2):
            preview.loc[preview.idx == idx, "sentiment"] = item["new_sentiment"]
    candidate = snapshot_metadata(preview.to_dict("records"), source_hashes, digest(candidate_log),
                                  approved=False, parent=parent["training_snapshot_id"])
    candidate.update(candidate_log=str(candidate_log), issues=issues,
                     note="Unapproved identity preview only; no candidate rows may be used for fitting. Correct hashes and obtain explicit per-decision approval before promotion.")
    return parent, candidate


def main():
    from src.data.dataset import _read_lines, resolve_split_paths
    from src.data.leakage_guard import sha256_file
    from src.utils.config import load_config, resolve_path
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-log", default="data/adjudication_candidates/d9ee48b.json")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    cfg = load_config("configs/base.yaml")
    paths = resolve_split_paths(resolve_path(cfg["data"]["raw_dir"]), "train")
    sents, labels, topics = map(_read_lines, paths)
    if not len(sents) == len(labels) == len(topics):
        raise ValueError("Train source line counts differ")
    train = pd.DataFrame([{"split": "train", "idx": i, "sent": unicodedata.normalize("NFC", s),
                           "sentiment": int(y), "topic": int(t)}
                          for i, (s, y, t) in enumerate(zip(sents, labels, topics)) if int(t) == 0])
    source = {name: sha256_file(path) for name, path in zip(("sents.txt", "sentiments.txt", "topics.txt"), paths)}
    parent, candidate = audit_candidate(train, source, "data/adjudication_log.json", args.candidate_log)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, payload in (("training_snapshot.json", parent), ("candidate_training_snapshot.json", candidate)):
        (out / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Candidate blocked; {len(candidate['issues'])} invalid decisions; approved snapshot unchanged")


if __name__ == "__main__":
    main()
