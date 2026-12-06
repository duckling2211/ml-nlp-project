"""Kiểm thử T1.3: số tham số PhoBERT và thống kê phân phối dữ liệu."""

from __future__ import annotations

import json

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
    assert s.loc["Tổng", "n"] == 11607
    assert s.loc["Validation", ["n_tiêu cực", "n_trung tính", "n_tích cực"]].tolist() == [405, 32, 714]


@pytest.mark.skipif(not HAS_DATA, reason="thiếu dữ liệu UIT-VSFC")
def test_split_stats_apply_t11_adjudication(tmp_path):
    # Câu trùng ở idx 11293 (tích cực) và 11417 (tiêu cực): T1.1 thống nhất thành tích cực
    log = tmp_path / "adjudication_log.json"
    log.write_text(json.dumps({"decisions": [{"split": "train", "idx": 11417, "action": "relabel",
                                              "old_sentiment": 0, "new_sentiment": 2}]}), encoding="utf-8")
    s = a.split_stats(adjudication_log=log).set_index("split")
    assert s.loc["Train", ["n", "n_tiêu cực", "n_trung tính", "n_tích cực"]].tolist() == [8166, 2908, 186, 5072]
    assert s.loc["Train", "imbalance_ratio"] == 27.27


def test_split_stats_from_frames():
    import pandas as pd

    frames = {sp: pd.DataFrame({"sentiment": ys}) for sp, ys in
              {"train": [0, 0, 1, 2, 2, 2, 2, 2], "dev": [0, 1, 2], "test": [0, 1, 2, 2]}.items()}
    s = a.split_stats(frames).set_index("split")
    assert s.loc["Train", "imbalance_ratio"] == 5.0
    assert s.loc["Tổng", ["n", "n_tích cực"]].tolist() == [15, 8]


def test_draw_architecture(tmp_path):
    out = tmp_path / "arch.png"
    a.draw_architecture(CFG, out)
    assert out.stat().st_size > 50_000
