from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.features.phobert_tokenizer import (
    DEFAULT_REVISION, PhoBERTTokenizer, TokenizerResourceError, profile_train_lengths,
    train_snapshot_digest, write_length_profile,
)


class FakeBPE:
    """One ID per segmented word, plus two boundary IDs; no network is used."""

    def __init__(self):
        self.calls = []

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        ids, masks = [], []
        for text in texts:
            row = [0] + [10 + sum(word.encode()) % 90 for word in text.split()] + [2]
            if kwargs["truncation"] and len(row) > kwargs["max_length"]:
                row = row[:kwargs["max_length"] - 1] + [2]
            mask = [1] * len(row)
            if kwargs["padding"] == "max_length":
                count = kwargs["max_length"] - len(row)
                row += [1] * count
                mask += [0] * count
            ids.append(row)
            masks.append(mask)
        return {"input_ids": ids, "attention_mask": masks}


@pytest.fixture
def encoder():
    return PhoBERTTokenizer(FakeBPE(), lambda text: text.replace("giảng viên", "giảng_viên"),
                            model_max_length=256, max_length=8)


def test_segmentation_before_bpe_and_repeatable_encoding(encoder):
    texts = ["GIẢNG VIÊN", "không hay", ""]
    output = encoder.encode_batch(texts)
    assert encoder.tokenizer.calls[0][0] == ["giảng_viên", "không hay", ""]
    assert output == encoder.encode_batch(texts)
    assert output["attention_mask"] == [[1, 1, 1, 0, 0, 0, 0, 0],
                                        [1, 1, 1, 1, 0, 0, 0, 0],
                                        [1, 1, 0, 0, 0, 0, 0, 0]]
    assert encoder.normalizer.policy == "keep"


def test_profile_uses_untruncated_train_only_lengths_and_provenance(encoder, train_rows, train_provenance):
    before = deepcopy(train_rows)
    profile = profile_train_lengths(train_rows, train_provenance, encoder, candidates=[3, 4, 8], batch_size=2)
    assert profile["sample_count"] == 3
    assert profile["histogram"] == {"3": 1, "4": 1, "7": 1}
    assert profile["maximum"] == 7
    assert profile["selected_max_length"] == 8
    np.testing.assert_allclose(profile["percentiles"]["P95"], np.percentile([7, 3, 4], 95))
    assert profile["selected_truncation_rate"] == 0
    assert profile["provenance"]["snapshot_sha256"] == train_snapshot_digest(train_rows)
    assert train_rows == before
    for _, options in encoder.tokenizer.calls:
        assert options["padding"] is False and options["truncation"] is False
        assert options["add_special_tokens"] is True and "max_length" not in options


def test_coverage_fallback_is_measured_not_assumed(encoder, train_rows, train_provenance):
    train_rows[0]["sent"] = "hay " * 300
    train_provenance["snapshot_sha256"] = train_snapshot_digest(train_rows)
    profile = profile_train_lengths(train_rows, train_provenance, encoder, candidates=[32, 512])
    assert profile["maximum"] == 302
    assert profile["selected_max_length"] == 256
    assert profile["coverage_target_met"] is False
    assert profile["selected_truncation_rate"] == pytest.approx(1 / 3)
    assert [r["max_length"] for r in profile["candidates"]] == [32, 256]


@pytest.mark.parametrize("split", ["dev", "test"])
def test_non_train_rows_rejected_before_encoding(split, encoder, train_rows, train_provenance):
    train_rows[0]["split"] = split
    with pytest.raises(ValueError, match="train"):
        profile_train_lengths(train_rows, train_provenance, encoder)
    assert encoder.tokenizer.calls == []


@pytest.mark.parametrize("mutation", ["unapproved", "digest", "count", "duplicate", "label", "source", "missing"])
def test_stale_or_invalid_snapshot_rejected_before_encoding(mutation, encoder, train_rows, train_provenance):
    if mutation == "unapproved":
        train_provenance["approved"] = False
    elif mutation == "digest":
        train_rows[0]["sent"] = "changed"
    elif mutation == "count":
        train_provenance["row_count"] = 200
    elif mutation == "duplicate":
        train_rows[1]["idx"] = train_rows[0]["idx"]
    elif mutation == "label":
        train_rows[0]["sentiment"] = 4
    elif mutation == "source":
        train_provenance["source_sha256"]["sents.txt"] = "invalid"
    else:
        train_rows[0].pop("idx")
    with pytest.raises(ValueError):
        profile_train_lengths(train_rows, train_provenance, encoder)
    assert encoder.tokenizer.calls == []


def test_snapshot_digest_covers_order_identity_text_and_label(train_rows):
    baseline = train_snapshot_digest(train_rows)
    assert train_snapshot_digest(train_rows[::-1]) != baseline
    train_rows[0]["sentiment"] = 2
    assert train_snapshot_digest(train_rows) != baseline


def test_bad_encoding_options_fail(encoder):
    with pytest.raises(TypeError):
        encoder.encode_batch("one sentence")
    with pytest.raises(ValueError):
        encoder.encode_batch([])
    for limit in (True, 1, 257, 4.5):
        with pytest.raises(ValueError):
            encoder.encode_batch(["hay"], max_length=limit)
    with pytest.raises(ValueError):
        encoder.encode_batch(["hay"], padding="magic")


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"candidates": []}, {"candidates": [True]}, {"target_coverage": "0.99"},
                                      {"target_coverage": 0}, {"target_coverage": float("nan")}])
def test_invalid_profile_settings_fail(encoder, train_rows, train_provenance, options):
    with pytest.raises(ValueError):
        profile_train_lengths(train_rows, train_provenance, encoder, **options)
    assert encoder.tokenizer.calls == []


def test_fake_measurements_cannot_overwrite_real_profile(tmp_path, encoder, train_rows, train_provenance):
    path = tmp_path / "profile.json"
    path.write_text('{"previous":true}')
    profile = profile_train_lengths(train_rows, train_provenance, encoder)
    with pytest.raises(ValueError, match="Injected"):
        write_length_profile(profile, path)
    assert json.loads(path.read_text()) == {"previous": True}


def test_unpinned_revision_rejected_without_loading_resources():
    with pytest.raises(ValueError, match="immutable"):
        PhoBERTTokenizer.from_pretrained(revision="main")


def test_config_factory_uses_frozen_values(tmp_path, monkeypatch):
    path = tmp_path / "phobert.yaml"
    path.write_text(f"model_name: vinai/phobert-base-v2\ntokenizer_revision: {DEFAULT_REVISION}\n"
                    "word_segmenter: pyvi\nnormalization_policy: keep\nmax_length: 96\n")
    captured = {}

    def loader(**kwargs):
        captured.update(kwargs)
        return "loaded"

    monkeypatch.setattr(PhoBERTTokenizer, "from_pretrained", loader)
    assert PhoBERTTokenizer.from_config(path, local_files_only=True) == "loaded"
    assert captured["max_length"] == 96
    assert captured["revision"] == DEFAULT_REVISION
    assert captured["local_files_only"] is True
    path.write_text(path.read_text().replace("word_segmenter: pyvi", "word_segmenter: silent-fallback"))
    with pytest.raises(ValueError, match="pyvi"):
        PhoBERTTokenizer.from_config(path)


def test_provenance_requires_approval_reference_and_integer_topic(encoder, train_rows, train_provenance):
    train_provenance["approval_reference"] = ""
    with pytest.raises(ValueError, match="approval_reference"):
        profile_train_lengths(train_rows, train_provenance, encoder)
    train_provenance["approval_reference"] = "synthetic-test-fixture-only"
    train_rows[0]["topic"] = 0.0
    with pytest.raises(ValueError, match="topic-0"):
        profile_train_lengths(train_rows, train_provenance, encoder)


def test_missing_resources_have_no_silent_fallback(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("not cached")

    monkeypatch.setitem(sys.modules, "pyvi", SimpleNamespace(ViTokenizer=SimpleNamespace(tokenize=lambda s: s)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=fail), AutoTokenizer=SimpleNamespace(from_pretrained=fail)))
    with pytest.raises(TokenizerResourceError, match="No fallback"):
        PhoBERTTokenizer.from_pretrained(local_files_only=True)


def test_real_loader_passes_pinned_revision_and_computes_position_limit(monkeypatch):
    calls = []

    class PhobertTokenizer(FakeBPE):
        model_max_length = 10**30
        bos_token_id, eos_token_id, pad_token_id = 0, 2, 1

    def config_loader(model, **kwargs):
        calls.append((model, kwargs))
        return SimpleNamespace(model_type="roberta", max_position_embeddings=258, pad_token_id=1)

    def tokenizer_loader(model, **kwargs):
        calls.append((model, kwargs))
        return PhobertTokenizer()

    monkeypatch.setitem(sys.modules, "pyvi", SimpleNamespace(ViTokenizer=SimpleNamespace(tokenize=lambda s: s)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=config_loader),
        AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_loader)))
    encoder = PhoBERTTokenizer.from_pretrained(local_files_only=True)
    assert encoder.model_max_length == 256
    assert all(options["revision"] == DEFAULT_REVISION for _, options in calls)
    assert encoder.metadata()["revision"] == DEFAULT_REVISION
