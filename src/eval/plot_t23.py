"""T2.3 - Vẽ hình cho báo cáo từ kết quả của ``src.eval.stats_eval``.

Sinh ra:
    docs/figures/roc_ovr_dev.png          - ROC One-vs-Rest từng lớp, mỗi mô hình một đường
    docs/figures/neutral_threshold_dev.png - Macro-F1 trên dev theo ngưỡng tau, đánh dấu tau*

Chạy (sau ``python -m src.eval.stats_eval ...``)::

    python -m src.eval.plot_t23
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.eval.stats_eval import LABEL_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "artifacts" / "eval"
FIG_DIR = ROOT / "docs" / "figures"

# Bảng màu phân loại cố định theo thứ tự mô hình (đã kiểm định cho người mù màu)
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
DISPLAY = {"logreg": "TF-IDF + LR", "linear_svm": "TF-IDF + Linear SVM", "phobert": "PhoBERT",
           "phobert_ce": "PhoBERT (CE)", "phobert_weighted": "PhoBERT (Weighted CE)",
           "phobert_focal_g1_5": "PhoBERT (Focal γ=1,5)", "phobert_focal_g2_0": "PhoBERT (Focal γ=2,0)"}
# Hình chỉ so sánh 3 mô hình cuối: 2 baseline T2.1 và biến thể PhoBERT được T2.2 chọn
DEFAULT_PLOT_MODELS = ("logreg", "linear_svm", "phobert_weighted")
CLASS_TITLES = {"tiêu cực": "Tiêu cực", "trung tính": "Trung tính", "tích cực": "Tích cực"}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _name(model: str) -> str:
    return DISPLAY.get(model, model)


def select_models(available, wanted=DEFAULT_PLOT_MODELS) -> list[str]:
    """Giữ thứ tự ``wanted`` (màu cố định theo mô hình); tối đa 3 đường mỗi hình."""
    models = [m for m in wanted if m in available] or list(available)
    if len(models) > len(SERIES):
        raise ValueError(f"tối đa {len(SERIES)} mô hình mỗi hình, nhận {models}; dùng --models")
    return models


def plot_roc(roc: dict, out_path: Path, wanted=DEFAULT_PLOT_MODELS) -> Path:
    models = select_models(roc["models"], wanted)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    for ax, cls in zip(axes, LABEL_NAMES):
        ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        for i, m in enumerate(models):
            c = roc["models"][m]["classes"][cls]
            ax.plot(c["fpr"], c["tpr"], color=SERIES[i], linewidth=2, drawstyle="steps-post",
                    label=f"{_name(m)} (AUC {c['auc']:.3f})")
        ax.set_title(f"{CLASS_TITLES[cls]} so với phần còn lại", color=TEXT, fontsize=11)
        ax.set_xlabel("Tỷ lệ dương tính giả (FPR)", color=TEXT_2, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        _style(ax)
        ax.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=TEXT)
    axes[0].set_ylabel("Tỷ lệ dương tính thật (TPR)", color=TEXT_2, fontsize=9)
    aucs = ", ".join(f"{_name(m)} {roc['models'][m]['macro_auc']:.3f}" for m in models)
    fig.suptitle(f"ROC One-vs-Rest trên tập dev (n = {roc['n_dev']}); AUC macro: {aucs}",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def plot_threshold(report: dict, out_path: Path, wanted=DEFAULT_PLOT_MODELS) -> Path:
    models = select_models(report["models"], wanted)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    best = max(report["models"][m]["threshold"]["macro_f1"] for m in models)
    for i, m in enumerate(models):
        thr = report["models"][m]["threshold"]
        color = SERIES[i]
        ax.plot(thr["grid"], thr["grid_macro_f1"], color=color, linewidth=2, label=f"{_name(m)}: quy tắc ngưỡng τ")
        ax.axhline(thr["argmax_macro_f1"], color=color, linewidth=1.2, linestyle=(0, (4, 3)),
                   label=f"{_name(m)}: argmax ({thr['argmax_macro_f1']:.3f})")
        tau = thr["tau_neutral"]
        if tau is not None:
            ax.plot([tau], [thr["macro_f1"]], marker="o", markersize=8, color=color,
                    markeredgecolor="white", markeredgewidth=2, zorder=5)
            # Nhãn đặt ngay trên điểm tau*; vùng trên đỉnh luôn trống nhờ ylim bên dưới
            ax.annotate(f"τ* = {tau:.2f}, Macro-F1 {thr['macro_f1']:.3f}", (tau, thr["macro_f1"]),
                        textcoords="offset points", xytext=(0, 10), ha="center", va="bottom",
                        fontsize=9, color=TEXT)
    ax.set_xlabel("Ngưỡng τ: dự đoán Trung tính khi P(trung tính) ≥ τ", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Macro-F1 trên dev", color=TEXT_2, fontsize=9)
    ax.set_title("Hiệu chỉnh ngưỡng lớp Trung tính trên tập dev", color=TEXT, fontsize=12)
    _style(ax)
    ax.set_ylim(top=best + 0.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=8.5, frameon=False, ncol=2,
              labelcolor=TEXT)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="T2.3 - hình ROC và đường ngưỡng tau")
    ap.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    ap.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    parser_default = ",".join(DEFAULT_PLOT_MODELS)
    ap.add_argument("--models", default=parser_default,
                    help="tối đa 3 mô hình, cách nhau bởi dấu phẩy")
    args = ap.parse_args(argv)
    roc = json.loads((args.eval_dir / "dev_roc_curves.json").read_text(encoding="utf-8"))
    report = json.loads((args.eval_dir / "dev_stats_report.json").read_text(encoding="utf-8"))
    wanted = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.models != parser_default:
        unknown = [m for m in wanted if m not in report["models"]]
        if unknown:
            ap.error(f"không có trong kết quả T2.3: {unknown}; có: {list(report['models'])}")
    for p in (plot_roc(roc, args.fig_dir / "roc_ovr_dev.png", wanted),
              plot_threshold(report, args.fig_dir / "neutral_threshold_dev.png", wanted)):
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
