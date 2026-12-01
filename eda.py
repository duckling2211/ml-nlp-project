# %% [markdown]
# # EDA Chuyên Sâu: Dữ Liệu Phản Hồi Sinh Viên Về Giảng Viên (UIT-VSFC)
#
# **Nguyên tắc phương pháp luận (Data Analysis Integrity):**
# 1. **Tách biệt train/dev/test:** N-gram, từ vựng đặc trưng, Monroe Log-Odds và
#    thống kê dấu hiệu diễn ngôn được ước lượng trên TRAIN. Dev/test chỉ được dùng
#    cho kiểm tra toàn vẹn, so sánh phân bố tổng quát và đo OOV so với vocabulary
#    đã học từ train. Các thống kê độ dài theo split là diagnostics mô tả phân bố,
#    không được dùng để chọn đặc trưng hay điều chỉnh mô hình dựa trên test.
# 2. **Kiểm định thống kê:** Kruskal-Wallis và Mann-Whitney U (Bonferroni) được
#    dùng cho độ dài câu, kèm effect size. P-value không tự nó chứng minh khác biệt
#    có ý nghĩa thực tiễn; cần đọc cùng độ lớn ảnh hưởng và phân bố mô tả.
# 3. **Không gán nhãn giả (No Pseudo-ABSA):** N-gram và dấu hiệu diễn ngôn chỉ là
#    mô tả/heuristic lexical trên văn bản. Chúng không tạo nhãn khía cạnh, không
#    chứng minh phạm vi phủ định hay quan hệ nhân-quả giữa cấu trúc và sentiment.

# %%
import collections
import math
import re
import sys
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Cấu hình hiển thị & đồ thị
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 1000)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

IN_JUPYTER = "ipykernel" in sys.modules

# Console Windows mặc định (cp1252/cp1258) không in được tiếng Việt -> ép UTF-8
if not IN_JUPYTER and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
SHOW_PLOTS = IN_JUPYTER  # Tự động hiển thị nếu chạy trong Notebook, không chặn terminal nếu chạy .py

# Có thể đặt biến môi trường UIT_VSFC_DATA_DIR để trỏ tới thư mục dữ liệu.
# Mặc định giữ hành vi cũ: tìm dữ liệu từ working directory hiện tại.
import os
DATA_DIR = Path(os.environ.get("UIT_VSFC_DATA_DIR", Path.cwd()/"data")).expanduser().resolve()
OUT_DIR = Path.cwd() / "output_eda"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
for d in (OUT_DIR, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
SPLITS = ["train", "dev", "test"]
SENT_NAMES = {0: "tiêu cực", 1: "trung tính", 2: "tích cực"}
SENT_ORDER = ["tiêu cực", "trung tính", "tích cực"]
TOPIC_NAMES = {
    0: "giảng viên",
    1: "chương trình đào tạo",
    2: "cơ sở vật chất",
    3: "khác",
}
LECTURER_TOPIC = 0
EXPECTED_SIZES = {"train": 11426, "dev": 1583, "test": 3166}


def show_df(df: pd.DataFrame, title: str | None = None, save_name: str | None = None) -> None:
    """In bảng gọn gàng trên cả Jupyter và Terminal, đồng thời lưu CSV nếu cần."""
    if title:
        print(f"\n--- {title} ---")
    if save_name:
        df.to_csv(TAB_DIR / save_name, encoding="utf-8-sig")
    if IN_JUPYTER:
        from IPython.display import display
        display(df)
    else:
        print(df.to_string())


def save_fig(fig: plt.Figure, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


# %% [markdown]
# ## Phần 1: Đọc Dữ Liệu, Kiểm Tra Toàn Vẹn & Rò Rỉ Chéo Tập (Toàn Bộ UIT-VSFC)

# %%
STANDARD_FILES = ("sents.txt", "sentiments.txt", "topics.txt")
FLAT_FILES = {
    "train": ("sents_a802b5.txt", "sentiments_1.txt", "topics_1.txt"),
    "dev": ("sents.txt", "sentiments_36857f.txt", "topics_470830.txt"),
    "test": ("sents_1.txt", "sentiments.txt", "topics.txt"),
}


def read_lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig") as f:
        return [line.rstrip("\r\n") for line in f]


def parse_labels(lines: list[str], name: str, split: str) -> list[int]:
    labels = []
    for i, x in enumerate(lines):
        val = x.strip()
        if not re.fullmatch(r"\d+", val):
            raise ValueError(f"{split}/{name}: nhãn không hợp lệ ở dòng {i + 1}: {x!r}")
        labels.append(int(val))
    return labels


def resolve_split_files(split: str) -> tuple[Path, Path, Path]:
    std = tuple(DATA_DIR / split / n for n in STANDARD_FILES)
    if all(p.is_file() for p in std):
        return std
    flat = tuple(DATA_DIR / n for n in FLAT_FILES[split])
    if all(p.is_file() for p in flat):
        return flat
    raise FileNotFoundError(f"Không tìm thấy đủ file cho tập '{split}' trong {DATA_DIR}")


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return re.sub(r"\s+", " ", s.strip().lower())


def normalize_no_punct(s: str) -> str:
    s = normalize_text(s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def is_empty_or_punct(s: str) -> bool:
    return len(re.sub(r"[\s\W_]+", "", s or "")) == 0


dfs = {}
for split in SPLITS:
    paths = resolve_split_files(split)
    sents, sen, top = (read_lines(p) for p in paths)
    if not (len(sents) == len(sen) == len(top)):
        raise ValueError(f"{split}: lệch số dòng ({len(sents)}, {len(sen)}, {len(top)})")
    if len(sents) != EXPECTED_SIZES[split]:
        print(f"[CẢNH BÁO] {split} có {len(sents)} dòng (kỳ vọng {EXPECTED_SIZES[split]})")
    # Chuẩn hóa Unicode NFC ngay trên cột văn bản phân tích, nhưng không thay đổi
    # nội dung ngữ nghĩa hay xóa dấu câu. File nguồn vẫn được giữ nguyên trên đĩa.
    sents = [unicodedata.normalize("NFC", x) for x in sents]
    dfs[split] = pd.DataFrame({
        "split": split,
        "idx": np.arange(len(sents)),
        "sent": sents,
        "sentiment": parse_labels(sen, paths[1].name, split),
        "topic": parse_labels(top, paths[2].name, split),
    })

all_df = pd.concat(dfs.values(), ignore_index=True)
all_df["key"] = all_df["sent"].map(normalize_text)
all_df["key_nopunct"] = all_df["sent"].map(normalize_no_punct)
all_df["is_empty"] = all_df["sent"].map(is_empty_or_punct)
all_df["is_nfc"] = all_df["sent"].map(lambda x: x == unicodedata.normalize("NFC", x))

invalid = all_df[~all_df["sentiment"].isin([0, 1, 2]) | ~all_df["topic"].isin([0, 1, 2, 3])]
if not invalid.empty:
    raise ValueError(f"Phát hiện {len(invalid)} dòng có nhãn ngoài miền hợp lệ!")

print("=== 1.1 KIỂM TRA CHẤT LƯỢNG DỮ LIỆU GỐC (TOÀN BỘ UIT-VSFC) ===")
print(f"Tổng số mẫu: {len(all_df)} | Theo tập: { {k: len(v) for k, v in dfs.items()} }")
print(f"Câu rỗng / chỉ dấu câu: {int(all_df['is_empty'].sum())}")
print(f"Câu chưa chuẩn hóa Unicode NFC: {int((~all_df['is_nfc']).sum())}")

# Kiểm tra trùng lặp nội bộ và rò rỉ giữa các tập (Data Leakage Audit)
dup_rows = []
for sp in SPLITS:
    g = all_df[all_df["split"] == sp]
    dup_rows.append({
        "tập": sp,
        "tổng_câu": len(g),
        "duy_nhất_chuẩn": g["key"].nunique(),
        "trùng_chuẩn": len(g) - g["key"].nunique(),
        "duy_nhất_bỏ_dấu_câu": g["key_nopunct"].nunique(),
        "trùng_bỏ_dấu_câu": len(g) - g["key_nopunct"].nunique(),
    })
show_df(pd.DataFrame(dup_rows).set_index("tập"), "Thống kê trùng lặp trong từng tập", "01_duplicates_per_split.csv")

sets_exact = {sp: set(all_df.loc[all_df["split"] == sp, "key"]) for sp in SPLITS}
sets_nopunct = {sp: set(all_df.loc[all_df["split"] == sp, "key_nopunct"]) for sp in SPLITS}
for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
    print(
        f"Rò rỉ chéo tập ({a} ∩ {b}): "
        f"chuẩn = {len(sets_exact[a] & sets_exact[b])} | "
        f"bỏ dấu câu = {len(sets_nopunct[a] & sets_nopunct[b])}"
    )

# Kiểm tra câu trùng nhưng mâu thuẫn nhãn (Label Noise / Ambiguity)
# Cùng một câu ở các topic khác nhau không nhất thiết là mâu thuẫn annotation.
# Vì vậy, conflict được xác định trong cùng khóa (text đã chuẩn hóa, topic).
conf_group = all_df.groupby(["key", "topic"])["sentiment"].nunique()
conf_keys = set(conf_group[conf_group > 1].index)
print(f"Số nhóm (text, topic) có nhiều sentiment label: {len(conf_keys)}")
if conf_keys:
    conflict_mask = pd.MultiIndex.from_frame(all_df[["key", "topic"]]).isin(conf_keys)
    conflict_rows = all_df.loc[conflict_mask].sort_values(["key", "topic"])
    show_df(
        conflict_rows[["split", "idx", "sent", "sentiment", "topic"]],
        "Các nhóm câu mâu thuẫn nhãn cần rà soát",
        "01_conflicting_labels.csv",
    )
# Lưu ý: script chỉ phát hiện và xuất danh sách để con người rà soát; không tự
# động xóa mẫu. Không được viết trong báo cáo rằng các mẫu đã bị loại khỏi train
# nếu chưa có bước adjudication/removal riêng và log số dòng thực sự bị loại.


# %%
def cramers_v(ct: pd.DataFrame) -> tuple[float, float, int, float]:
    """Tính Chi-square, p-value, bậc tự do và Cramér's V từ bảng chéo."""
    chi2, p, dof, _ = stats.chi2_contingency(ct.values)
    n = ct.values.sum()
    r, k = ct.shape
    denom = n * min(r - 1, k - 1)
    v = math.sqrt(chi2 / denom) if denom > 0 else 0.0
    return chi2, p, dof, v


# Phân bố chủ đề (Topic) qua các tập & kiểm định tính đồng nhất phân bố
topic_ct = pd.crosstab(all_df["split"], all_df["topic"].map(TOPIC_NAMES)).reindex(SPLITS)
topic_pct = (topic_ct.div(topic_ct.sum(axis=1), axis=0) * 100).round(2)
show_df(topic_ct, "Số lượng mẫu theo Chủ đề (Topic) trên toàn bộ UIT-VSFC", "01_topic_counts.csv")
show_df(topic_pct, "Tỉ lệ (%) theo Chủ đề trên từng tập", "01_topic_pct.csv")

chi2_t, p_t, dof_t, v_t = cramers_v(topic_ct)
print(
    f"Kiểm định đồng nhất phân bố Topic giữa train/dev/test: "
    f"chi2 = {chi2_t:.2f} (dof={dof_t}), p = {p_t:.4f}, Cramér's V = {v_t:.4f} "
    f"({'liên hệ rất nhỏ' if v_t < 0.05 else 'có mức liên hệ lớn hơn'})"
)

# Tương quan Topic x Sentiment trên tập TRAIN (để thấy đặc thù của chủ đề Giảng viên)
train_all = all_df[all_df["split"] == "train"]
ts_ct = pd.crosstab(
    train_all["topic"].map(TOPIC_NAMES),
    train_all["sentiment"].map(SENT_NAMES),
).reindex(columns=SENT_ORDER)
ts_pct = (ts_ct.div(ts_ct.sum(axis=1), axis=0) * 100).round(2)
show_df(ts_pct, "Phân bố cảm xúc (%) theo từng Chủ đề (trên tập TRAIN)", "01_train_topic_by_sentiment_pct.csv")
chi2_ts, p_ts, dof_ts, v_ts = cramers_v(ts_ct)
print(
    f"Liên hệ giữa Topic và Sentiment (trên train): "
    f"chi2 = {chi2_ts:.2f} (dof={dof_ts}), p = {p_ts:.2e}, Cramér's V = {v_ts:.4f}"
)


# %% [markdown]
# ## Phần 2: Phân Tích Tập Mục Tiêu – Chủ Đề Giảng Viên (`topic == 0`)
# ### 2.1 Mất cân bằng lớp & Các ngưỡng Baseline lý thuyết

# %%
lec = all_df[all_df["topic"] == LECTURER_TOPIC].copy()
lec["sent_name"] = lec["sentiment"].map(SENT_NAMES)
lec["tokens"] = lec["sent"].str.split()
lec["n_tok"] = lec["tokens"].str.len()
lec["n_char"] = lec["sent"].str.len()

sent_ct = pd.crosstab(lec["split"], lec["sent_name"]).reindex(index=SPLITS, columns=SENT_ORDER, fill_value=0)
sent_pct = (sent_ct.div(sent_ct.sum(axis=1), axis=0) * 100).round(2)
show_df(sent_ct, "Số lượng mẫu theo Cảm xúc – Chủ đề Giảng viên", "02_lec_sentiment_counts.csv")
show_df(sent_pct, "Tỉ lệ (%) theo Cảm xúc – Chủ đề Giảng viên", "02_lec_sentiment_pct.csv")

chi2_s, p_s, dof_s, v_s = cramers_v(sent_ct)
print(
    f"Kiểm định đồng nhất phân bố Sentiment giữa train/dev/test (Giảng viên): "
    f"chi2 = {chi2_s:.2f} (dof={dof_s}), p = {p_s:.4f}, Cramér's V = {v_s:.4f}"
)

# Tính Imbalance Ratio (IR) và Baseline lý thuyết trên train -> đánh giá trên dev/test
lec_train = lec[lec["split"] == "train"].copy()
lec_dev = lec[lec["split"] == "dev"].copy()
lec_test = lec[lec["split"] == "test"].copy()

train_counts = lec_train["sentiment"].value_counts().sort_index()
ir = train_counts.max() / train_counts.min()
maj_class = int(train_counts.idxmax())
priors = (train_counts / len(lec_train)).values

# Macro-F1 lý thuyết của bộ phân loại đoán toàn lớp đa số (Majority Classifier) trên dev
dev_counts = lec_dev["sentiment"].value_counts().reindex([0, 1, 2], fill_value=0).values
maj_acc_dev = dev_counts[maj_class] / dev_counts.sum()
maj_macro_f1_dev = (2 * maj_acc_dev / (1 + maj_acc_dev)) / 3.0  # 2 lớp thiểu số có F1 = 0
# Macro-F1 kỳ vọng của bộ phân loại ngẫu nhiên theo phân bố tiên nghiệm (Stratified Random)
strat_macro_f1_dev = float(np.mean(priors))

print(f"\nImbalance Ratio (IR = N_max / N_min trên train): {ir:.2f}x ({train_counts.max()} vs {train_counts.min()})")
print(f"Ngưỡng Majority Baseline trên dev: Accuracy = {maj_acc_dev * 100:.2f}%, Macro-F1 = {maj_macro_f1_dev:.4f}")
print(f"Ngưỡng Stratified Random Baseline trên dev: Macro-F1 kỳ vọng = {strat_macro_f1_dev:.4f}")
print("-> Diễn giải: accuracy có thể bị chi phối bởi lớp đa số. Dùng Macro-F1 và "
      "báo cáo từng lớp; chiến lược xử lý mất cân bằng cần được so sánh thực nghiệm trên dev.")

# Biểu đồ phân bố cảm xúc theo tập
fig, ax = plt.subplots(figsize=(7, 4))
sent_pct.plot(kind="bar", rot=0, ax=ax, color=["#d95f02", "#7570b3", "#1b9e77"], width=0.72)
ax.set_ylabel("Tỉ lệ (%)")
ax.set_xlabel("Tập dữ liệu")
ax.set_title("Phân bố nhãn cảm xúc theo tập dữ liệu (Chủ đề Giảng viên)")
ax.set_ylim(0, 75)
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=8.5, padding=2)
save_fig(fig, "01_sentiment_distribution_by_split.png")


# %% [markdown]
# ### 2.2 Phân bố độ dài câu & Kiểm định phi tham số giữa các lớp cảm xúc

# %%
def length_summary(df: pd.DataFrame, group_col: str, order: list[str]) -> pd.DataFrame:
    rows = []
    for k in order:
        sub = df.loc[df[group_col] == k, "n_tok"]
        q25, q50, q75, q90, q95, q99 = np.percentile(sub, [25, 50, 75, 90, 95, 99])
        rows.append({
            "nhóm": k,
            "n": len(sub),
            "mean": round(sub.mean(), 2),
            "std": round(sub.std(), 2),
            "min": int(sub.min()),
            "P25": round(q25, 1),
            "median": round(q50, 1),
            "P75": round(q75, 1),
            "IQR": round(q75 - q25, 1),
            "P90": round(q90, 1),
            "P95": round(q95, 1),
            "P99": round(q99, 1),
            "max": int(sub.max()),
            "skewness": round(float(sub.skew()), 2),
        })
    return pd.DataFrame(rows).set_index("nhóm")


# Bảng này là phép so sánh phân bố tổng quát giữa các split (distribution
# diagnostic), không dùng nhãn dev/test để khám phá lexical features.
show_df(length_summary(lec, "split", SPLITS), "Thống kê độ dài whitespace token theo split (distribution diagnostic)", "02_length_by_split.csv")
show_df(
    length_summary(lec_train, "sent_name", SENT_ORDER),
    "Thống kê số token/câu theo Cảm xúc (trên tập TRAIN)",
    "02_train_length_by_sentiment.csv",
)

# Kiểm định Kruskal-Wallis & Mann-Whitney U hậu kiểm (trên tập TRAIN)
groups_tok = [lec_train.loc[lec_train["sent_name"] == s, "n_tok"].values for s in SENT_ORDER]
kw_stat, kw_p = stats.kruskal(*groups_tok)
n_tr = len(lec_train)
eps_sq = kw_stat / ((n_tr**2 - 1) / (n_tr + 1))  # Epsilon-squared effect size cho Kruskal-Wallis
print(
    f"\nKruskal-Wallis độ dài câu giữa 3 lớp cảm xúc (train): "
    f"H = {kw_stat:.2f}, p = {kw_p:.2e}, epsilon^2 = {eps_sq:.4f}"
)

pair_rows = []
pairs = [("tiêu cực", "tích cực"), ("tiêu cực", "trung tính"), ("tích cực", "trung tính")]
for a, b in pairs:
    xa = lec_train.loc[lec_train["sent_name"] == a, "n_tok"].values
    xb = lec_train.loc[lec_train["sent_name"] == b, "n_tok"].values
    u_stat, p_val = stats.mannwhitneyu(xa, xb, alternative="two-sided")
    p_bonf = min(p_val * len(pairs), 1.0)
    # Mann-Whitney U của mẫu A: U/(nA*nB) ước lượng P(A > B) (với ties
    # được xử lý theo mid-ranks). r_rb = 2P(A>B)-1; dấu dương nghĩa A có xu
    # hướng dài hơn B. Đây là effect size, không phải p-value.
    r_rb = (2.0 * u_stat) / (len(xa) * len(xb)) - 1.0
    pair_rows.append({
        "cặp_so_sánh": f"{a} vs {b}",
        "median_A": np.median(xa),
        "median_B": np.median(xb),
        "U_stat": u_stat,
        "p_bonferroni": f"{p_bonf:.2e}",
        "rank_biserial_r": round(r_rb, 3),
    })
show_df(pd.DataFrame(pair_rows), "Hậu kiểm Mann-Whitney U độ dài câu (hiệu chỉnh Bonferroni)", "02_length_posthoc.csv")

# Biểu đồ Boxplot + Phân phối tích lũy (ECDF) độ dài câu trên train
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4))
box_data = [lec_train.loc[lec_train["sent_name"] == s, "n_tok"].clip(upper=60) for s in SENT_ORDER]
bp = axs[0].boxplot(box_data, patch_artist=True, showfliers=False)
# Đặt nhãn trục riêng: tham số labels= đã bị đổi tên thành tick_labels= ở matplotlib >= 3.9
axs[0].set_xticks(range(1, len(SENT_ORDER) + 1), SENT_ORDER)
for patch, color in zip(bp["boxes"], ["#d95f02", "#7570b3", "#1b9e77"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
axs[0].set_ylabel("Số token / câu")
axs[0].set_title("Phân bố độ dài câu theo cảm xúc (Train, ẩn outlier)")

for s, color in zip(SENT_ORDER, ["#d95f02", "#7570b3", "#1b9e77"]):
    vals = np.sort(lec_train.loc[lec_train["sent_name"] == s, "n_tok"].values)
    ecdf = np.arange(1, len(vals) + 1) / len(vals)
    axs[1].plot(vals, ecdf, label=s, color=color, linewidth=1.8)
p95_all = float(np.percentile(lec_train["n_tok"], 95))
p99_all = float(np.percentile(lec_train["n_tok"], 99))
axs[1].axvline(p95_all, color="gray", linestyle="--", linewidth=1,
               label=f"P95 whitespace tokens = {p95_all:.0f}")
axs[1].axvline(p99_all, color="black", linestyle=":", linewidth=1.2,
               label=f"P99 whitespace tokens = {p99_all:.0f}")
axs[1].set_xlim(0, 80)
axs[1].set_xlabel("Số token / câu")
axs[1].set_ylabel("Tỉ lệ tích lũy (ECDF)")
axs[1].set_title("ECDF độ dài theo whitespace token (không phải PhoBERT subword)")
axs[1].legend(fontsize=8.5)
save_fig(fig, "02_sentence_length_analysis.png")


# %% [markdown]
# ## Phần 3: Phân Tích Từ Vựng, N-Gram, OOV & Monroe Weighted Log-Odds (Trên `train`)

# %%
PUNCT = set(list(".,!?;:-()\"'…+/*[]{}=<>@#$%^&~`|\\") + ["...", "..", "``", "''"])
STOPWORDS = set(
    "là và của có các thì được cho một mà để em ở với này đã cũng khi nhiều như còn đó vào ra lại cả nên bị thế".split()
)


def clean_tokens(s: str) -> list[str]:
    """Tách theo whitespace và bỏ dấu câu ở biên token.

    Đây vẫn là syllable/whitespace tokenization, KHÔNG phải Vietnamese word
    segmentation. Token chữ như 'nhưng,' trở thành 'nhưng'; punctuation-only
    token bị loại. Các placeholder chữ như 'colonsmile' vẫn được giữ.
    """
    out = []
    for raw in (s or "").split():
        tok = raw.lower()
        tok = re.sub(r"^[^\w]+|[^\w]+$", "", tok, flags=re.UNICODE)
        if tok and not all(ch in PUNCT for ch in tok):
            out.append(tok)
    return out


def get_ngrams(tokens: list[str], n: int) -> list[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


lec_train["clean_toks"] = lec_train["sent"].map(clean_tokens)
lec_dev["clean_toks"] = lec_dev["sent"].map(clean_tokens)
lec_test["clean_toks"] = lec_test["sent"].map(clean_tokens)

# 3.1 Thống kê từ vựng & Độ phủ ngoài từ vựng (OOV) từ train -> dev/test
train_vocab_cnt = collections.Counter(t for toks in lec_train["clean_toks"] for t in toks)
train_vocab_set = set(train_vocab_cnt.keys())
# sklearn min_df=2 là document frequency >= 2, không phải token occurrence >= 2.
train_doc_freq = collections.Counter(
    token for toks in lec_train["clean_toks"] for token in set(toks)
)
train_vocab_df2 = {w for w, dfreq in train_doc_freq.items() if dfreq >= 2}
total_train_toks = sum(train_vocab_cnt.values())
hapax_cnt = sum(1 for c in train_vocab_cnt.values() if c == 1)

print("=== 3.1 TỪ VỰNG & OOV (TỪ TRAIN SANG DEV/TEST) ===")
print(f"Tổng số token (train): {total_train_toks:,}")
print(f"Kích thước từ vựng |V| (train): {len(train_vocab_set):,} | TTR: {len(train_vocab_set)/total_train_toks:.4f}")
print(f"Vocabulary còn lại nếu áp dụng min_df=2 (document frequency): {len(train_vocab_df2):,}")
print("Lưu ý: OOV ở đây là lexical OOV theo whitespace token; không phải OOV của PhoBERT/BPE.")
print(f"Hapax legomena (xuất hiện 1 lần trong train): {hapax_cnt:,} ({hapax_cnt/len(train_vocab_set)*100:.1f}% |V|)")

oov_rows = []
for sp_name, df_sp in [("dev", lec_dev), ("test", lec_test)]:
    sp_toks = [t for toks in df_sp["clean_toks"] for t in toks]
    sp_types = set(sp_toks)
    oov_occ = sum(1 for t in sp_toks if t not in train_vocab_set)
    # OOV so với vocabulary đã lọc theo document frequency >= 2.
    # Đây là phép mô phỏng vocabulary cutoff của min_df=2, không phải tokenizer.
    oov_occ_df2 = sum(1 for t in sp_toks if t not in train_vocab_df2)
    oov_types = sp_types - train_vocab_set
    oov_rows.append({
        "tập_đánh_giá": sp_name,
        "tổng_token": len(sp_toks),
        "OOV_lượt_xuất_hiện_(%)": round(oov_occ / len(sp_toks) * 100, 2),
        "OOV_nếu_vocab_train_df_ge_2_(%)": round(oov_occ_df2 / len(sp_toks) * 100, 2),
        "số_từ_vựng_tập": len(sp_types),
        "OOV_từ_vựng_mới_(%)": round(len(oov_types) / len(sp_types) * 100, 2),
    })
show_df(pd.DataFrame(oov_rows).set_index("tập_đánh_giá"), "Tỉ lệ từ ngoài từ vựng (OOV Rate)", "03_oov_rates.csv")

# Chỉ báo cáo OOV rate ở dev/test; không khai thác danh sách token OOV của
# dev/test để thiết kế vocabulary/feature. Việc xem ví dụ lỗi chính tả nên làm
# trên train hoặc trong một quy trình error analysis tách biệt sau khi chốt mô hình.

# 3.2 Phân loại token đặc biệt / nhiễu tiền xử lý trên TRAIN
WEIRD_CODE_RE = re.compile(r"^(colon\w*|fraction|wzjwz\w*)$")


def classify_special_token(tok: str) -> str | None:
    t = tok.strip(".,!?;:()\"'[]{}+=/*%$-").lower()
    if not t:
        return None
    if t.startswith("colon"):
        return "emoticon_token (colon...)"
    if t == "fraction" or t.startswith("wzjwz"):
        return "placeholder (fraction/wzjwz)"
    if re.fullmatch(r"\d+([.,]\d+)?", t):
        return "số_thuần_túy"
    if re.search(r"\d", t) and re.search(r"[^\W\d_]", t):
        return "chữ_lẫn_số (vd: 8h, 7h30)"
    if re.search(r"[^\w\s]", t):
        return "ký_tự_đặc_biệt"
    return None


spec_records = []
for _, row in lec_train.iterrows():
    for raw_t in row["sent"].split():
        cat = classify_special_token(raw_t)
        if cat:
            spec_records.append((cat, raw_t.lower(), row["sent_name"]))

spec_df = pd.DataFrame(spec_records, columns=["nhóm_token", "token", "sent_name"])
if not spec_df.empty:
    spec_ct = pd.crosstab(spec_df["nhóm_token"], spec_df["sent_name"]).reindex(columns=SENT_ORDER, fill_value=0)
    spec_ct["tổng"] = spec_ct.sum(axis=1)
    show_df(spec_ct.sort_values("tổng", ascending=False), "Phân bố token đặc biệt theo cảm xúc (Train)", "03_special_tokens_train.csv")

# Top N-gram (Unigram, Bigram, Trigram) trên TRAIN
fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, n_gram, label in zip(axs, [1, 2, 3], ["Unigram (bỏ stopword)", "Bigram", "Trigram"]):
    cnt = collections.Counter()
    for toks in lec_train["clean_toks"]:
        if n_gram == 1:
            toks_use = [t for t in toks if t not in STOPWORDS]
            cnt.update(toks_use)
        else:
            cnt.update(get_ngrams(toks, n_gram))
    top_items = cnt.most_common(15)[::-1]
    if top_items:
        words, freqs = zip(*top_items)
        ax.barh(words, freqs, color="#2b5c8f")
    else:
        ax.text(0.5, 0.5, "Không có n-gram", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(f"Top 15 {label} (Train)")
    ax.set_xlabel("Tần suất")
save_fig(fig, "03_top_ngrams_train.png")


# %%
# 3.3 Monroe et al. (2008) Weighted Log-Odds Ratio với Informative Dirichlet Prior
# Một triển khai theo Monroe et al. (2008): so sánh lớp mục tiêu với phần còn lại
# bằng log-odds có informative Dirichlet prior và z-score xấp xỉ.
# Counts ở đây là SỐ LẦN N-GRAM XUẤT HIỆN, không phải số câu chứa n-gram.
# prior_strength=0.05 đặt tổng prior alpha_0 = 5% tổng số n-gram trong corpus;
# prior phân bổ theo tần suất nền gộp (target + rest). Đây là lựa chọn phân tích,
# không phải hằng số phổ quát; nên kiểm tra độ nhạy với ngưỡng/prior khác nhau.
# Vì tokens được tách theo whitespace, bigram/trigram có thể là chuỗi âm tiết,
# chưa chắc tương ứng một/two/three từ đã word-segmented.
def monroe_log_odds_zscore(
    df: pd.DataFrame,
    target_sent: int,
    ngram_n: int = 2,
    min_count: int = 10,
    prior_strength: float = 0.05,
) -> pd.DataFrame:
    c_i = collections.Counter()  # lớp mục tiêu
    c_j = collections.Counter()  # phần còn lại (One-vs-Rest)
    for _, row in df.iterrows():
        grams = get_ngrams(row["clean_toks"], ngram_n)
        if row["sentiment"] == target_sent:
            c_i.update(grams)
        else:
            c_j.update(grams)

    bg = c_i + c_j
    vocab = [w for w, c in bg.items() if c >= min_count]
    n_i = sum(c_i.values())
    n_j = sum(c_j.values())
    n_bg = sum(bg.values())
    alpha_0 = prior_strength * n_bg  # tổng khối lượng prior tỷ lệ thuận quy mô corpus

    rows = []
    for w in vocab:
        alpha_w = alpha_0 * (bg[w] / n_bg)
        y_iw = c_i[w] + alpha_w
        y_jw = c_j[w] + alpha_w
        denom_i = n_i + alpha_0 - y_iw
        denom_j = n_j + alpha_0 - y_jw
        delta = math.log(y_iw / denom_i) - math.log(y_jw / denom_j)
        sigma2 = (1.0 / y_iw) + (1.0 / y_jw)
        z = delta / math.sqrt(sigma2)
        rows.append({
            "ngram": w,
            "freq_lớp": c_i[w],
            "freq_còn_lại": c_j[w],
            "z_score": round(z, 2),
        })
    res = pd.DataFrame(rows).sort_values("z_score", ascending=False)
    return res


print("=== 3.3 ĐẶC TRƯNG N-GRAM PHÂN BIỆT LỚP (MONROE WEIGHTED LOG-ODDS Z-SCORE, TRAIN) ===")
for s_id, s_name in SENT_NAMES.items():
    min_c = 5 if s_id == 1 else 12  # lớp trung tính cỡ mẫu nhỏ hơn nên hạ ngưỡng tần suất tối thiểu
    bi_df = monroe_log_odds_zscore(lec_train, target_sent=s_id, ngram_n=2, min_count=min_c)
    tri_df = monroe_log_odds_zscore(lec_train, target_sent=s_id, ngram_n=3, min_count=max(4, min_c - 3))
    merged = pd.concat(
        [
            bi_df.head(12).reset_index(drop=True),
            tri_df.head(12).reset_index(drop=True),
        ],
        axis=1,
        keys=[f"Bigram ({s_name})", f"Trigram ({s_name})"],
    )
    show_df(merged, f"Top đặc trưng nổi bật nhất của lớp: {s_name.upper()}", f"03_monroe_zscore_class_{s_id}.csv")


# %% [markdown]
# ## Phần 4: Phân Tích Hiện Tượng Diễn Ngôn & Ngữ Nghĩa (Trên `train`)
# Khảo sát các cấu trúc ngôn ngữ dễ gây lỗi cho mô hình Bag-of-Words / Linear truyền thống:
# - **Từ nối tương phản (`nhưng`, `tuy nhiên`, `mặc dù`, ...):** câu pha trộn khen + chê.
# - **Phủ định (`không`, `chưa`, `chẳng`, ...):** tách bạch cụm cố định không mang nghĩa phủ định (`không gian`, `không khí`, `không những`).
# - **Phó từ mức độ (Intensifiers vs Diminishers):** phân biệt từ tăng cấp (`rất`, `quá`, `cực kỳ`) với từ giảm nhẹ/phê bình lịch sự (`hơi`, `khá`).
# - **Cấu trúc góp ý / câu hỏi (`?`, `nên`, `cần`, `mong`, `đề nghị`).

# %%
CONTRAST_WORDS = ["nhưng", "tuy nhiên", "tuy", "mặc dù", "dù", "song"]
NEG_WORDS = ["không", "chưa", "chẳng", "chả", "ko", "k", "hok", "hông", "đâu có"]
NEG_FALSE_FRIENDS = ["không những", "không chỉ", "không gian", "không khí", "không ngừng"]
BOOSTERS = ["rất", "quá", "cực kỳ", "siêu", "lắm", "vô cùng", "hết sức"]
DIMINISHERS = ["hơi", "khá", "tương đối", "có vẻ", "hình như", "chút"]
SUGGEST_WORDS = ["nên", "cần", "mong", "đề nghị", "hy vọng", "hi vọng"]


def normalize_for_phrase_match(s: str) -> str:
    """Chuẩn hóa biên dấu câu thành khoảng trắng để match phrase ổn định hơn.

    Đây là lexical matching heuristic: không phân tích cú pháp, phạm vi phủ định,
    mệnh đề hay nghĩa ngữ cảnh. Các từ đồng hình vẫn có thể gây false positive.
    """
    text = unicodedata.normalize("NFC", (s or "").lower())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return " " + re.sub(r"\s+", " ", text).strip() + " "


def contains_any(s: str, phrases: list[str]) -> bool:
    ps = normalize_for_phrase_match(s)
    return any(f" {p} " in ps for p in phrases)


def contains_true_negation(s: str) -> bool:
    ps = normalize_for_phrase_match(s)
    # Loại các cụm ngoại lệ trước khi tìm từ phủ định độc lập.
    for ff in NEG_FALSE_FRIENDS:
        ps = ps.replace(f" {ff} ", " ")
    return any(f" {w} " in ps for w in NEG_WORDS)


discourse_patterns = {
    "Tương phản (nhưng/tuy nhiên/...)": lambda s: contains_any(s, CONTRAST_WORDS),
    "Phủ định thực (không/chưa/...)": contains_true_negation,
    "Tăng cấp (rất/quá/cực kỳ/...)": lambda s: contains_any(s, BOOSTERS),
    "Giảm nhẹ - 'hơi'": lambda s: contains_any(s, ["hơi"]),
    "Giảm nhẹ - 'khá'": lambda s: contains_any(s, ["khá"]),
    "Góp ý/Đề nghị (nên/cần/mong/...)": lambda s: contains_any(s, SUGGEST_WORDS),
    "Có dấu chấm hỏi (?)": lambda s: "?" in s,
    "Có dấu chấm than (!)": lambda s: "!" in s,
}

disc_rows = []
for label, fn in discourse_patterns.items():
    mask = lec_train["sent"].map(fn)
    sub = lec_train[mask]
    dist = sub["sent_name"].value_counts(normalize=True).reindex(SENT_ORDER, fill_value=0) * 100
    disc_rows.append({
        "hiện_tượng_diễn_ngôn": label,
        "số_câu_(train)": int(mask.sum()),
        "tỉ_lệ_train_(%)": round(mask.mean() * 100, 2),
        "%_tiêu_cực": round(dist["tiêu cực"], 1),
        "%_trung_tính": round(dist["trung tính"], 1),
        "%_tích_cực": round(dist["tích cực"], 1),
    })

disc_df = pd.DataFrame(disc_rows).set_index("hiện_tượng_diễn_ngôn")
show_df(disc_df, "Phân bố cảm xúc theo các hiện tượng diễn ngôn (Train)", "04_discourse_phenomena_train.csv")

# Biểu đồ stacked bar cho các hiện tượng diễn ngôn
fig, ax = plt.subplots(figsize=(9.5, 4.5))
plot_disc = disc_df[["%_tiêu_cực", "%_trung_tính", "%_tích_cực"]].iloc[::-1]
plot_disc.plot(kind="barh", stacked=True, ax=ax, color=["#d95f02", "#7570b3", "#1b9e77"], width=0.7)
positive_train_pct = (lec_train["sentiment"].eq(2).mean() * 100)
ax.axvline(positive_train_pct, color="black", linestyle="--", linewidth=1,
           label=f"Tỉ lệ Tích cực chung ({positive_train_pct:.1f}%)")
ax.set_xlabel("Tỉ lệ phân bố cảm xúc (%)")
ax.set_ylabel("")
ax.set_title("Phân bố nhãn theo dấu hiệu diễn ngôn (Train; liên hệ mô tả)")
# Giữ thứ tự handle/label do Matplotlib tạo ra, tránh gán nhãn lệch cột.
ax.legend(loc="lower right", fontsize=8.5)
save_fig(fig, "04_discourse_sentiment_shift.png")


# %% [markdown]
# ## Phần 5: Phân Tích Chuyên Sâu Lớp Thiểu Số `trung tính` (2.3%) & Các Ca Khó

# %%
neu_train = lec_train[lec_train["sentiment"] == 1].copy()
neu_train["has_contrast"] = neu_train["sent"].map(lambda s: contains_any(s, CONTRAST_WORDS))
neu_train["has_neg"] = neu_train["sent"].map(contains_true_negation)
neu_train["has_suggest"] = neu_train["sent"].map(lambda s: contains_any(s, SUGGEST_WORDS))
neu_train["is_short_fragment"] = neu_train["n_tok"] <= 6

print(f"=== 5. KHẢO SÁT CẤU TRÚC LỚP THIỂU SỐ 'TRUNG TÍNH' (N = {len(neu_train)} TRONG TRAIN) ===")
neg_median = lec_train.loc[lec_train["sentiment"] == 0, "n_tok"].median()
pos_median = lec_train.loc[lec_train["sentiment"] == 2, "n_tok"].median()
print(f"Độ dài trung vị: {neu_train['n_tok'].median():.1f} tokens (tiêu cực: {neg_median:.1f}; tích cực: {pos_median:.1f})")
print(f"- Câu ngắn / cụm danh từ rời rạc (<= 6 tokens): {neu_train['is_short_fragment'].mean()*100:.1f}%")
print(f"- Câu có từ nối tương phản (khen + chê cân bằng): {neu_train['has_contrast'].mean()*100:.1f}%")
print(f"- Câu có phủ định: {neu_train['has_neg'].mean()*100:.1f}%")
print(f"- Câu mang tính góp ý / nêu hiện trạng (nên/cần/mong): {neu_train['has_suggest'].mean()*100:.1f}%")

show_df(
    neu_train.sample(min(12, len(neu_train)), random_state=SEED)[["idx", "n_tok", "sent"]],
    "Mẫu ngẫu nhiên các câu Trung tính trong Train",
    "05_neutral_samples_train.csv",
)


# %% [markdown]
# ## Phần 6: Bảng Tổng Hợp Ánh Xạ Kết Quả EDA -> Quyết Định Mô Hình Hóa

# %%
# Các con số dưới đây được tạo trực tiếp từ dataframe hiện tại, tránh hard-code
# các kết quả có thể thay đổi khi dữ liệu/phiên bản dataset thay đổi.
conflict_group_count = len(conf_keys)
neg_train = lec_train[lec_train["sentiment"] == 0]
neg_with_neg_marker = neg_train["sent"].map(contains_true_negation).mean() if len(neg_train) else float("nan")
positive_pct_train = lec_train["sentiment"].eq(2).mean() * 100
negative_pct_train = lec_train["sentiment"].eq(0).mean() * 100
neutral_pct_train = lec_train["sentiment"].eq(1).mean() * 100
p95_ws = np.percentile(lec_train["n_tok"], 95)
p99_ws = np.percentile(lec_train["n_tok"], 99)
summary_implications = pd.DataFrame([
    {
        "Khía_cạnh_EDA": "Toàn vẹn & Trùng lặp",
        "Phát_hiện_định_lượng": f"{int(all_df['is_empty'].sum())} câu rỗng/chỉ dấu câu; {conflict_group_count} nhóm (text, topic) có sentiment không nhất quán; kết quả giao nhau giữa split được báo cáo riêng ở bảng kiểm tra.",
        "Hàm_ý_xử_lý_&_Mô_hình": "Rà soát/adjudicate các nhóm nhãn mâu thuẫn trước khi huấn luyện. Script hiện chỉ xuất danh sách, KHÔNG tự động xóa mẫu; chỉ kết luận đã loại khi có bước xử lý và log riêng.",
    },
    {
        "Khía_cạnh_EDA": "Mất cân bằng lớp",
        "Phát_hiện_định_lượng": f"Train: tích cực {positive_pct_train:.1f}%, tiêu cực {negative_pct_train:.1f}%, trung tính {neutral_pct_train:.1f}% (IR = {ir:.2f}x).",
        "Hàm_ý_xử_lý_&_Mô_hình": "Dùng Macro-F1 và báo cáo precision/recall/F1 từng lớp; so sánh class_weight, focal loss hoặc resampling trên train bằng validation dev. Không mặc định kỹ thuật nào sẽ tốt hơn.",
    },
    {
        "Khía_cạnh_EDA": "Độ dài câu",
        "Phát_hiện_định_lượng": f"Train: P95 = {p95_ws:.0f}, P99 = {p99_ws:.0f}, max = {int(lec_train['n_tok'].max())} whitespace tokens.",
        "Hàm_ý_xử_lý_&_Mô_hình": "Các percentile hiện đo theo whitespace/syllable token, không phải PhoBERT subword. Chọn max_length sau khi chạy tokenizer thực tế và đo truncation rate; không suy ra trực tiếp 64/128 từ bảng này.",
    },
    {
        "Khía_cạnh_EDA": "Đơn vị từ & OOV",
        "Phát_hiện_định_lượng": f"OOV dev = {oov_rows[0]['OOV_lượt_xuất_hiện_(%)']}% lượt whitespace token so với vocabulary train; min_df=2 được mô phỏng bằng document frequency.",
        "Hàm_ý_xử_lý_&_Mô_hình": "Với TF-IDF, thử nghiệm n-gram và min_df trên train/dev; fit vectorizer chỉ trên train. PhoBERT cần tokenizer/word segmentation phù hợp và phép đo subword riêng.",
    },
    {
        "Khía_cạnh_EDA": "Token đặc biệt",
        "Phát_hiện_định_lượng": "Bảng token đặc biệt là số lượt xuất hiện theo nhóm/token trong train; placeholder và emoticon-like token cần được kiểm tra ngữ cảnh.",
        "Hàm_ý_xử_lý_&_Mô_hình": "Không xóa token colon/placeholder một cách mặc định. So sánh giữ/bỏ/chuẩn hóa bằng ablation; không suy luận nguồn gốc token nếu chưa đối chiếu tài liệu dataset.",
    },
    {
        "Khía_cạnh_EDA": "Phủ định, tương phản & mức độ",
        "Phát_hiện_định_lượng": f"{neg_with_neg_marker*100:.1f}% câu tiêu cực train có ít nhất một lexical negation marker theo heuristic hiện tại; các bảng còn lại là P(sentiment | marker).",
        "Hàm_ý_xử_lý_&_Mô_hình": "Giữ các marker có khả năng mang tín hiệu trong thí nghiệm ban đầu; đây là dấu hiệu từ vựng, chưa xác định phạm vi phủ định, mệnh đề hay tác động nhân quả.",
    },
])
show_df(summary_implications, "Tổng hợp quyết định kỹ thuật từ bằng chứng EDA", "06_eda_to_modeling_decisions.csv")
print(f"\nHoàn tất! Toàn bộ bảng CSV và biểu đồ 300 DPI đã được lưu tại: {OUT_DIR}")

q1, q3 = lec_train["n_tok"].quantile([.25, .75]); fence = q3 + 1.5*(q3-q1)
print((lec_train["n_tok"] > fence).sum(), (lec_train["n_tok"] > fence).mean()*100)
print(lec_train.nlargest(5, "n_tok")[["idx", "n_tok", "sent_name"]])