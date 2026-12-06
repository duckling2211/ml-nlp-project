"""T1.3 - Thống kê phân phối dữ liệu và đặc tả kiến trúc PhoBERT + Classification Head.

Sinh ra:
    docs/tables/data_split_stats.csv          - tỷ lệ Train/Validation/Test, phân bố lớp, IR
    docs/tables/model_architecture_specs.csv  - số tham số từng tầng của PhoBERT-base-v2 + head
    docs/figures/phobert_architecture.png     - sơ đồ kiến trúc (300 DPI)

Số tham số được tính bằng công thức từ ``configs/phobert_base_v2_config.json``
(cấu hình gốc của vinai/phobert-base-v2), và có thể đối chiếu với mô hình
``RobertaForSequenceClassification`` dựng từ cùng cấu hình (``--verify``).

Chạy::

    python -m src.analysis.architecture_specs            # bảng + hình
    python -m src.analysis.architecture_specs --verify   # thêm đối chiếu bằng transformers
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "phobert_base_v2_config.json"
DATA_DIR = ROOT / "data"
TABLE_DIR = ROOT / "docs" / "tables"
FIG_DIR = ROOT / "docs" / "figures"

NUM_LABELS = 3
SPLITS = ("train", "dev", "test")
SPLIT_NAMES = {"train": "Train", "dev": "Validation", "test": "Test"}
CLASS_NAMES = ("tiêu cực", "trung tính", "tích cực")


# ======================================================== phân phối dữ liệu

def split_stats(splits: dict[str, pd.DataFrame] | None = None,
                adjudication_log: str | Path = "data/adjudication_log.json") -> pd.DataFrame:
    """Số mẫu, tỷ lệ mỗi tập và phân bố lớp (chỉ chủ đề Giảng viên).

    Dữ liệu lấy qua loader của T1.1 (``src.data.dataset.load_lecturer_splits``), nên đã
    áp dụng ``data/adjudication_log.json`` (sửa nhãn mẫu trùng trong Train).
    """
    if splits is None:
        from src.data.dataset import load_lecturer_splits
        splits = load_lecturer_splits(adjudication_log=adjudication_log, write_manifest=False)
    rows = []
    for split in SPLITS:
        ys = splits[split]["sentiment"].tolist()
        counts = [ys.count(c) for c in range(NUM_LABELS)]
        rows.append({"split": SPLIT_NAMES[split], "n": len(ys),
                     **{f"n_{name}": c for name, c in zip(CLASS_NAMES, counts)}})

    df = pd.DataFrame(rows)
    total = df["n"].sum()
    df["pct_of_total"] = (100 * df["n"] / total).round(2)
    for name in CLASS_NAMES:
        df[f"pct_{name}"] = (100 * df[f"n_{name}"] / df["n"]).round(2)
    counts = df[[f"n_{n}" for n in CLASS_NAMES]]
    df["imbalance_ratio"] = (counts.max(axis=1) / counts.min(axis=1)).round(2)

    total_row = {"split": "Tổng", "n": int(total), "pct_of_total": 100.0}
    for name in CLASS_NAMES:
        c = int(df[f"n_{name}"].sum())
        total_row[f"n_{name}"] = c
        total_row[f"pct_{name}"] = round(100 * c / total, 2)
    tot_counts = [total_row[f"n_{n}"] for n in CLASS_NAMES]
    total_row["imbalance_ratio"] = round(max(tot_counts) / min(tot_counts), 2)
    df = pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)

    cols = ["split", "n", "pct_of_total"] + [f"n_{n}" for n in CLASS_NAMES] \
        + [f"pct_{n}" for n in CLASS_NAMES] + ["imbalance_ratio"]
    return df[cols]


# ======================================================== số tham số

@dataclass(frozen=True)
class Layer:
    block: str
    component: str
    shape: str
    params: int
    repeat: int = 1
    activation: str = ""
    note: str = ""

    @property
    def total(self) -> int:
        return self.params * self.repeat


def load_config(path: Path = CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def linear(n_in: int, n_out: int) -> int:
    return n_in * n_out + n_out


def architecture_layers(cfg: dict, num_labels: int = NUM_LABELS) -> list[Layer]:
    """Liệt kê tham số theo đúng cấu trúc RobertaForSequenceClassification.

    RobertaForSequenceClassification không dùng pooler; head nhận vector của
    token đầu câu <s>: dropout -> dense(H, H) + tanh -> dropout -> out_proj(H, C).
    """
    h, v, p = cfg["hidden_size"], cfg["vocab_size"], cfg["max_position_embeddings"]
    t, ff, L = cfg["type_vocab_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    act = cfg["hidden_act"].upper()
    ln = 2 * h
    return [
        Layer("Embeddings", "Word embeddings", f"{v} × {h}", v * h, note="từ điển BPE 64.001 token"),
        Layer("Embeddings", "Position embeddings", f"{p} × {h}", p * h, note="tối đa 256 token + 2 vị trí đệm"),
        Layer("Embeddings", "Token type embeddings", f"{t} × {h}", t * h),
        Layer("Embeddings", "LayerNorm", f"2 × {h}", ln),
        Layer("Encoder", "Self-attention Q, K, V", f"3 × ({h} × {h} + {h})", 3 * linear(h, h), L,
              "Softmax", f"{heads} đầu chú ý, mỗi đầu {h // heads} chiều"),
        Layer("Encoder", "Attention output dense", f"{h} × {h} + {h}", linear(h, h), L),
        Layer("Encoder", "Attention LayerNorm", f"2 × {h}", ln, L, note="Add & Norm"),
        Layer("Encoder", "FFN intermediate", f"{h} × {ff} + {ff}", linear(h, ff), L, act),
        Layer("Encoder", "FFN output", f"{ff} × {h} + {h}", linear(ff, h), L),
        Layer("Encoder", "FFN LayerNorm", f"2 × {h}", ln, L, note="Add & Norm"),
        Layer("Classification head", "Dense", f"{h} × {h} + {h}", linear(h, h), 1, "Tanh",
              "trên vector token <s>"),
        Layer("Classification head", "Output projection", f"{h} × {num_labels} + {num_labels}",
              linear(h, num_labels), 1, "Softmax", "3 lớp cảm xúc"),
    ]


def specs_table(cfg: dict, num_labels: int = NUM_LABELS) -> pd.DataFrame:
    layers = architecture_layers(cfg, num_labels)
    rows = [{"block": x.block, "component": x.component, "shape": x.shape,
             "params_per_layer": x.params, "repeat": x.repeat, "params_total": x.total,
             "trainable": True, "activation": x.activation, "note": x.note} for x in layers]
    df = pd.DataFrame(rows)
    grand = int(df["params_total"].sum())
    df["pct_of_model"] = (100 * df["params_total"] / grand).round(3)

    summary = []
    for block in ("Embeddings", "Encoder", "Classification head"):
        s = int(df.loc[df.block == block, "params_total"].sum())
        summary.append({"block": block, "component": "Tổng khối", "params_total": s,
                        "trainable": True, "pct_of_model": round(100 * s / grand, 3)})
    summary.append({"block": "Toàn mô hình", "component": "Tổng", "params_total": grand,
                    "trainable": True, "pct_of_model": 100.0,
                    "note": f"≈ {grand / 1e6:.1f}M tham số, tất cả đều huấn luyện được khi fine-tune"})
    out = pd.concat([df, pd.DataFrame(summary)], ignore_index=True)
    # Dòng tổng để trống các cột này; giữ kiểu số nguyên thay vì float
    for col in ("params_per_layer", "repeat", "params_total"):
        out[col] = out[col].astype("Int64")
    return out


def total_params(cfg: dict, num_labels: int = NUM_LABELS) -> int:
    return sum(x.total for x in architecture_layers(cfg, num_labels))


def count_with_transformers(cfg: dict, num_labels: int = NUM_LABELS) -> tuple[int, int]:
    """(tổng, huấn luyện được) từ mô hình dựng bằng transformers (khởi tạo ngẫu nhiên)."""
    from transformers import RobertaConfig, RobertaForSequenceClassification

    model = RobertaForSequenceClassification(RobertaConfig(**cfg, num_labels=num_labels))
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# ======================================================== sơ đồ kiến trúc

def draw_architecture(cfg: dict, out_path: Path, num_labels: int = NUM_LABELS) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    layers = architecture_layers(cfg, num_labels)

    def block_sum(name: str) -> int:
        return sum(x.total for x in layers if x.block == name)

    def fmt(n: int) -> str:
        # Kiểu số Việt Nam: 49,35M ; 592.899
        return f"{n / 1e6:.2f}M".replace(".", ",") if n >= 1e6 else f"{n:,}".replace(",", ".")

    h, ff, L = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    heads, maxpos = cfg["num_attention_heads"], cfg["max_position_embeddings"] - 2
    per_layer = sum(x.params for x in layers if x.block == "Encoder")

    colors = {
        "io": ("#f3f4f6", "#6b7280"),
        "pre": ("#e8f1fb", "#1f5fa8"),
        "emb": ("#e6f4ef", "#1b9e77"),
        "enc": ("#fff4e5", "#d97706"),
        "head": ("#f1eefb", "#6d5bd0"),
        "out": ("#fdeee6", "#d95f02"),
    }

    fig, ax = plt.subplots(figsize=(8.6, 13.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 150)
    ax.axis("off")

    def box(x, y, w, hh, title, lines=(), kind="pre", fs=10.5):
        face, edge = colors[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    linewidth=1.4, facecolor=face, edgecolor=edge))
        n = len(lines)
        ty = y + hh / 2 + n * 3.3 / 2
        ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, weight="bold", color="#1c2430")
        for i, line in enumerate(lines):
            ax.text(x + w / 2, ty - 3.3 * (i + 1), line, ha="center", va="center", fontsize=8.6, color="#374151")

    def arrow(y_from, y_to, x=50):
        ax.add_patch(FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>", mutation_scale=13,
                                     linewidth=1.3, color="#4b5563"))

    def side(y, text, color="#6b7280"):
        ax.text(97, y, text, ha="right", va="center", fontsize=8.6, color=color, style="italic")

    ax.text(50, 147.5, "Kiến trúc PhoBERT-base-v2 + Classification Head", ha="center",
            fontsize=13.5, weight="bold", color="#1c2430")
    ax.text(50, 144.2, "Phân loại cảm xúc 3 lớp cho phản hồi sinh viên về giảng viên (UIT-VSFC, topic = 0)",
            ha="center", fontsize=9.2, color="#4b5563")

    box(20, 134.5, 60, 6, "Câu phản hồi", ['"thầy dạy rất nhiệt tình"'], "io")
    arrow(134.3, 131.4)
    box(14, 122.5, 72, 8.4, "Tách từ tiếng Việt + BPE tokenizer",
        ["VnCoreNLP / pyvi → thầy dạy rất nhiệt_tình",
         f"<s> thầy dạy rất nhiệt_tình </s>  (max_length ≤ {maxpos})"], "pre")
    arrow(122.2, 119.3)
    box(14, 108.6, 72, 10.2, "Embeddings",
        ["Word (64.001 × 768) + Position (258 × 768) + Type (1 × 768)",
         "→ LayerNorm → Dropout(0,1)"], "emb")
    side(113.7, fmt(block_sum("Embeddings")), colors["emb"][1])
    arrow(108.3, 104.8)

    # Khối encoder lặp L lần
    face, edge = colors["enc"]
    ax.add_patch(FancyBboxPatch((8, 51), 84, 53, boxstyle="round,pad=0.4,rounding_size=2",
                                linewidth=1.6, facecolor="#fffaf2", edgecolor=edge, linestyle="--"))
    ax.text(11, 101.6, f"Transformer Encoder × {L}", fontsize=11, weight="bold", color=edge, va="center")
    ax.text(89, 101.6, f"{fmt(per_layer)} / tầng · {fmt(block_sum('Encoder'))} tổng", ha="right",
            va="center", fontsize=8.6, color=edge, style="italic")

    box(16, 88.5, 68, 9.5, f"Multi-Head Self-Attention ({heads} đầu × {h // heads} chiều)",
        ["Q, K, V = XW_Q, XW_K, XW_V  (768 × 768 mỗi ma trận)",
         "Attention = Softmax(QKᵀ / √64) · V"], "enc", fs=10)
    arrow(88.2, 85.6)
    box(16, 79.6, 68, 5.6, "Add & LayerNorm", ["X' = LayerNorm(X + Dropout(Attention(X)))"], "enc", fs=10)
    arrow(79.3, 76.6)
    box(16, 62.6, 68, 13.6, "Feed-Forward Network",
        [f"Linear {h} → {ff}  →  GELU",
         f"Linear {ff} → {h}  →  Dropout(0,1)",
         "GELU(x) = x · Φ(x)"], "enc", fs=10)
    arrow(62.3, 59.7)
    box(16, 53.7, 68, 5.6, "Add & LayerNorm", ["H = LayerNorm(X' + FFN(X'))"], "enc", fs=10)

    arrow(51, 47.6)
    box(14, 40.5, 72, 6.8, "Lấy vector ngữ cảnh của token <s>",
        [f"vector h của <s>, kích thước {h}  (RoBERTa không dùng pooler)"], "head", fs=10)
    arrow(40.2, 37.2)
    box(14, 23.6, 72, 13.4, "Classification Head",
        [f"Dropout(0,1) → Dense {h} → {h} → Tanh",
         f"Dropout(0,1) → Linear {h} → {num_labels} (logits z)",
         "p = Softmax(z),  pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)"], "head")
    side(30.3, fmt(block_sum("Classification head")), colors["head"][1])
    arrow(23.3, 21.3)
    box(14, 11.6, 72, 9.3, "Quy tắc quyết định (T2.3)",
        ["Trung tính nếu p(trung tính) ≥ τ*, ngược lại",
         "lấy lớp lớn hơn giữa tiêu cực và tích cực"], "out")
    arrow(11.3, 8.4)
    box(20, 2.2, 60, 5.8, "Nhãn: tiêu cực / trung tính / tích cực", (), "io")

    total = total_params(cfg, num_labels)
    total_vn = f"{total:,}".replace(",", ".")
    ax.text(50, -2.6, f"Tổng: {total_vn} tham số (≈ {total / 1e6:.0f} triệu), tất cả huấn luyện được khi fine-tune. "
            "Hàm mất mát: CE, Weighted CE, Focal Loss (T2.2).", ha="center", fontsize=8.3, color="#4b5563")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ======================================================== chạy

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T1.3 - phân phối dữ liệu và kiến trúc PhoBERT")
    ap.add_argument("--verify", action="store_true", help="đối chiếu số tham số bằng transformers")
    ap.add_argument("--adjudication-log", default="data/adjudication_log.json",
                    help="log sửa nhãn của T1.1 áp dụng cho Train")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    stats = split_stats(adjudication_log=args.adjudication_log)
    stats.to_csv(TABLE_DIR / "data_split_stats.csv", index=False, encoding="utf-8-sig")
    print(stats.to_string(index=False))

    specs = specs_table(cfg)
    specs.to_csv(TABLE_DIR / "model_architecture_specs.csv", index=False, encoding="utf-8-sig")
    total = total_params(cfg)
    print(f"\nTổng tham số (công thức): {total:,}")

    if args.verify:
        t, tr = count_with_transformers(cfg)
        print(f"Đối chiếu transformers: tổng {t:,}, huấn luyện được {tr:,}")
        if t != total:
            raise SystemExit("Số tham số không khớp với transformers")

    draw_architecture(cfg, FIG_DIR / "phobert_architecture.png")
    print(f"Đã ghi {TABLE_DIR / 'data_split_stats.csv'}, {TABLE_DIR / 'model_architecture_specs.csv'}, "
          f"{FIG_DIR / 'phobert_architecture.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
