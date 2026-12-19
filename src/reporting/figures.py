"""Publication panels from pinned historical CSV rows, without any model execution."""
from pathlib import Path


def plot_panels(evidence, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    folder = Path(folder)
    font_path = folder.parent / "fonts/texgyretermes-regular.otf"
    font_manager.fontManager.addfont(font_path)
    outputs = []
    settings = {"font.family": "TeX Gyre Termes", "font.size": 9,
                "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                "xtick.labelsize": 8, "ytick.labelsize": 8,
                "svg.fonttype": "path", "svg.hashsalt": "uit-vsfc-ieee-report-v1"}
    with plt.rc_context(settings):
        for name, rows, xkey, metrics, size in (
            ("classical_curves", evidence["curves"], "train_size", ("accuracy", "macro_f1"), (7.1, 3.4)),
            ("phobert_curves", [r for r in evidence["epochs"] if r["variant_id"] == "weighted"],
             "epoch", ("loss", "accuracy", "macro_f1"), (7.1, 2.1)),
        ):
            groups = ("logreg", "linear_svm") if name == "classical_curves" else ("weighted",)
            fig, axes = plt.subplots(len(groups), len(metrics), figsize=size, squeeze=False, layout="constrained")
            for i, group in enumerate(groups):
                selected = [r for r in rows if r.get("model", r.get("variant_id")) == group]
                for j, metric in enumerate(metrics):
                    ax = axes[i, j]
                    for split, color, marker in (("train", "black", "o"), ("dev", "#555555", "s")):
                        ax.plot([float(r[xkey]) for r in selected], [float(r[f"{split}_{metric}"]) for r in selected],
                                color=color, marker=marker, markersize=3, linewidth=1,
                                linestyle="-" if split == "train" else "--", label=split)
                    ax.set_title(f"{'LR' if group == 'logreg' else 'SVM' if group == 'linear_svm' else 'PhoBERT weighted CE'}: {metric.replace('_', '-')}")
                    ax.set_xlabel("Training samples" if xkey == "train_size" else "Epoch")
                    ax.set_ylabel("Loss" if metric == "loss" else "Score")
                    ax.grid(alpha=0.25, linewidth=0.4)
                    ax.legend(frameon=False)
            # Bind the actual bundled font file, even if the host has another Termes version.
            for item in fig.findobj(matplotlib.text.Text):
                item.set_fontproperties(font_manager.FontProperties(fname=str(font_path), size=item.get_fontsize()))
            target = folder / f"{name}.svg"
            fig.savefig(target, metadata={"Date": "2026-12-19T00:00:00Z"})
            # Matplotlib emits trailing blanks in SVG path lines; keep generated diffs clean.
            target.write_text("\n".join(line.rstrip() for line in target.read_text(encoding="utf-8").splitlines()).rstrip() + "\n", encoding="utf-8", newline="\n")
            plt.close(fig)
            outputs.append(target)
    return outputs
