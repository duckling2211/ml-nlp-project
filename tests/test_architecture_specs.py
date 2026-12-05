"""Kiểm thử T1.3: số tham số PhoBERT và thống kê phân phối dữ liệu."""

from __future__ import annotations

import pytest

from src.analysis import architecture_specs as a

CFG = a.load_config()
HAS_DATA = (a.DATA_DIR / "train" / "sentiments.txt").is_file()


def test_config_is_phobert_base_v2():
    assert (CFG["hidden_size"], CFG["num_hidden_layers"], CFG["num_attention_heads"]) == (768, 12, 12)
    assert (CFG["vocab_size"], CFG["max_position_embeddings"]) == (64001, 258)


def test_total_params():
    assert a.total_params(CFG) == 135_000_579


def test_block_totals():
    specs = a.specs_table(CFG)
    blocks = specs[specs.component == "Tổng khối"].set_index("block")["params_total"]
    assert blocks["Embeddings"] == 49_353_216
    assert blocks["Encoder"] == 12 * 7_087_872 == 85_054_464
    assert blocks["Classification head"] == 590_592 + 2_307
    total = specs.loc[specs.block == "Toàn mô hình", "params_total"].item()
    assert total == blocks.sum()


def test_head_scales_with_num_labels():
    diff = a.total_params(CFG, num_labels=5) - a.total_params(CFG, num_labels=3)
    assert diff == 2 * (768 + 1)


def test_linear_counts_weight_and_bias():
    assert a.linear(768, 3) == 768 * 3 + 3


def test_matches_transformers():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    total, trainable = a.count_with_transformers(CFG)
    assert total == trainable == a.total_params(CFG)


@pytest.mark.skipif(not HAS_DATA, reason="thiếu dữ liệu UIT-VSFC")
def test_split_stats_match_wbs():
    s = a.split_stats().set_index("split")
    assert s.loc[["Train", "Validation", "Test"], "n"].tolist() == [8166, 1151, 2290]
    assert s.loc[["Train", "Validation", "Test"], "pct_of_total"].tolist() == [70.35, 9.92, 19.73]
    assert s.loc["Train", "imbalance_ratio"] == 27.26
    assert s.loc["Tổng", "n"] == 11607


def test_draw_architecture(tmp_path):
    out = tmp_path / "arch.png"
    a.draw_architecture(CFG, out)
    assert out.stat().st_size > 50_000
