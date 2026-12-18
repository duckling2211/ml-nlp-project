import hashlib
import json

import pandas as pd
import pytest

from src.data.apply_adjudication import apply_train_adjudication


def test_copied_hash_rejected_before_label_changes(tmp_path):
    frame = pd.DataFrame([{"split": "train", "idx": 4, "sent": "thầy dạy hay", "sentiment": 0, "topic": 0}])
    decision = {"split": "train", "idx": 4, "action": "relabel", "old_sentiment": 0, "new_sentiment": 2,
                "sent_sha256": hashlib.sha256(b"different sentence").hexdigest(), "reason": "Reviewed",
                "approval": {"status": "approved", "reference": "fixture review"}}
    path = tmp_path / "log.json"
    path.write_text(json.dumps({"decisions": [decision]}))
    with pytest.raises(ValueError, match="hash.*4|4.*hash"):
        apply_train_adjudication(frame, path)
    assert frame.sentiment.tolist() == [0]


def make_decision(frame, **updates):
    row = frame.iloc[0]
    return {"split": "train", "idx": int(row.idx), "action": "relabel", "old_sentiment": int(row.sentiment),
            "new_sentiment": 2, "sent_sha256": hashlib.sha256(row.sent.encode()).hexdigest(), "reason": "Reviewed sentence",
            "approval": {"status": "approved", "reference": "fixture review"}, **updates}


def synthetic_train():
    return pd.DataFrame([{"split": "train", "idx": 4, "sent": "thầy dạy hay", "sentiment": 0, "topic": 0}])


@pytest.mark.parametrize("changes,match", [({"old_sentiment": 1}, "old label"), ({"idx": 5}, "exactly one"),
    ({"split": "dev"}, "train"), ({"new_sentiment": 7}, "new label"), ({"approval": {}}, "approval"),
    ({"reason": ""}, "reasoning")])
def test_unverified_decisions_blocked(tmp_path, changes, match):
    frame = synthetic_train()
    log = tmp_path / "log.json"
    log.write_text(json.dumps({"decisions": [make_decision(frame, **changes)]}))
    with pytest.raises(ValueError, match=match):
        apply_train_adjudication(frame, log)


def test_duplicates_and_pending_candidates_blocked(tmp_path):
    frame = synthetic_train()
    log = tmp_path / "log.json"
    decision = make_decision(frame)
    log.write_text(json.dumps({"decisions": [decision, decision]}))
    with pytest.raises(ValueError, match="Duplicate"):
        apply_train_adjudication(frame, log)
    log.write_text(json.dumps({"status": "blocked", "decisions": [decision]}))
    with pytest.raises(ValueError, match="not approved"):
        apply_train_adjudication(frame, log)


def test_snapshot_lineage_changes_without_modifying_old_artifacts(tmp_path):
    from src.data.training_snapshot import audit_candidate
    frame = synthetic_train()
    approved, candidate = tmp_path / "approved.json", tmp_path / "candidate.json"
    approved.write_text(json.dumps({"decisions": []}))
    candidate.write_text(json.dumps({"decisions": [make_decision(frame)]}))
    historical = tmp_path / "old-model.json"
    historical.write_text("frozen original model metadata")
    before = historical.read_bytes()
    source = {name: "a" * 64 for name in ("sents.txt", "sentiments.txt", "topics.txt")}
    parent, preview = audit_candidate(frame, source, approved, candidate)
    assert parent["approved"] is True
    assert preview["approved"] is False  # Audit never approves a candidate, even if each entry validates.
    assert preview["parent_training_snapshot_id"] == parent["training_snapshot_id"]
    assert preview["training_snapshot_id"] != parent["training_snapshot_id"]
    assert historical.read_bytes() == before
    assert frame.sentiment.tolist() == [0]


def test_real_candidate_cannot_enter_fitting(monkeypatch):
    from pathlib import Path
    from src.data.feature_splits import load_feature_splits
    original = Path.open
    def no_test(path, *args, **kwargs):
        if "test" in path.parts and "data" in path.parts:
            raise AssertionError("Snapshot verification must not read test")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", no_test)
    with pytest.raises(ValueError, match="hash mismatch"):
        load_feature_splits(splits=("train",), adjudication_log="data/adjudication_candidates/d9ee48b.json")
    frames, provenance = load_feature_splits(splits=("train",))
    saved = json.loads(Path("data/processed/training_snapshot.json").read_text())
    assert provenance["training_snapshot_id"] == saved["training_snapshot_id"]
    assert provenance["adjudication_sha256"] == saved["adjudication_sha256"]
    assert len(frames["train"]) == saved["row_count"]
