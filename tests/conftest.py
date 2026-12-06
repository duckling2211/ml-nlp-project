"""Synthetic T1.1-shaped rows only; these fixtures are not dataset adjudication."""

from copy import deepcopy
import hashlib

import pytest

from src.features.phobert_tokenizer import train_snapshot_digest


@pytest.fixture
def train_rows():
    return [
        {"split": "train", "idx": 4, "sent": "không rõ nhưng khá tốt", "sentiment": 0, "topic": 0},
        {"split": "train", "idx": 17, "sent": "giảng viên", "sentiment": 1, "topic": 0},
        {"split": "train", "idx": 30, "sent": "rất hay", "sentiment": 2, "topic": 0},
    ]


@pytest.fixture
def train_provenance(train_rows):
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    return deepcopy({
        "schema_version": 1, "split": "train", "approved": True,
        "approval_reference": "synthetic-test-fixture-only",
        "row_count": len(train_rows), "snapshot_sha256": train_snapshot_digest(train_rows),
        "source_sha256": {name: digest("fixture-" + name)
                          for name in ("sents.txt", "sentiments.txt", "topics.txt")},
        "adjudication_sha256": digest("fixture-adjudication"),
    })
