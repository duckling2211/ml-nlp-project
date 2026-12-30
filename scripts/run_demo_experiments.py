"""Diagnostic experiments for (1) 7-aspect overlap/co-triggering and (2) Word Cloud convergence.

Uses ONLY the train split (topic == 0, Lecturer) from data/train so dev/test remain untouched.
Outputs a human-readable report to artifacts/experiments/demo_aspect_wordcloud_audit.txt.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from api.aspects import (
    analyze_aspects,
    load_aspects_config,
    match_clause_aspects,
    split_contrast_clauses,
)
from api.demo_db import normalize_feature_token
from api.main import ModelHub


def load_train_lecturer_samples(root: Path = ROOT_DIR) -> list[dict[str, Any]]:
    """Read UIT-VSFC data/train rows with topic == 0 (Lecturer) only."""
    train_dir = root / "data" / "train"
    sents = (train_dir / "sents.txt").read_text(encoding="utf-8").splitlines()
    sentiments = (train_dir / "sentiments.txt").read_text(encoding="utf-8").splitlines()
    topics = (train_dir / "topics.txt").read_text(encoding="utf-8").splitlines()
    assert len(sents) == len(sentiments) == len(topics), "Mismatched train file lengths"

    rows = []
    for idx, (s, y, t) in enumerate(zip(sents, sentiments, topics)):
        if int(t.strip()) == 0 and s.strip():
            rows.append({"idx": idx, "text": s.strip(), "gold_label": int(y.strip())})
    return rows


def matched_keywords_by_aspect(clause: str, aspects: list[dict[str, Any]]) -> dict[str, list[str]]:
    lowered = f" {clause.lower()} "
    hits: dict[str, list[str]] = {}
    for asp in aspects:
        kws = []
        for kw in asp.get("keywords") or []:
            if re.search(rf"(?<!\w){re.escape(kw.lower())}(?!\w)", lowered, flags=re.UNICODE):
                kws.append(kw)
        if kws:
            hits[asp["id"]] = kws
    return hits


def run_aspect_experiment(
    samples: list[dict[str, Any]],
    hub: ModelHub,
    model_id: str,
    *,
    max_samples: int,
    seed: int,
) -> tuple[str, dict[str, Any]]:
    cfg = load_aspects_config()
    aspects = cfg["aspects"]
    aspect_ids = [a["id"] for a in aspects]
    label_vi = {a["id"]: a["label_vi"] for a in aspects}
    markers = cfg.get("contrast_markers", [])

    rng = random.Random(seed)
    pool = samples if max_samples <= 0 or max_samples >= len(samples) else rng.sample(samples, max_samples)

    total_docs = len(pool)
    docs_with_aspect = 0
    total_clauses = 0
    clauses_multi_aspect = 0

    asp_sentiment_counts: dict[str, Counter[int]] = {aid: Counter() for aid in aspect_ids}
    same_clause_pairs: Counter[tuple[str, str]] = Counter()
    same_clause_examples: dict[tuple[str, str], list[str]] = defaultdict(list)
    kw_collision_pairs: Counter[tuple[str, str, str, str]] = Counter()

    # Review-level signed co-occurrence: same polarity ([+]X[+]Y, [-]X[-]Y) vs opposite ([+]X[-]Y)
    doc_aspect_presence: Counter[str] = Counter()
    doc_same_pol_pos: Counter[tuple[str, str]] = Counter()
    doc_same_pol_neg: Counter[tuple[str, str]] = Counter()
    doc_opp_pol: Counter[tuple[str, str]] = Counter()
    doc_any_pair: Counter[tuple[str, str]] = Counter()

    t0 = time.perf_counter()
    for row in pool:
        text = row["text"]
        clauses = split_contrast_clauses(text, markers)
        for cl in clauses:
            total_clauses += 1
            kw_hits = matched_keywords_by_aspect(cl, aspects)
            hit_ids = sorted(kw_hits.keys())
            if len(hit_ids) >= 2:
                clauses_multi_aspect += 1
                for a, b in itertools.combinations(hit_ids, 2):
                    same_clause_pairs[(a, b)] += 1
                    if len(same_clause_examples[(a, b)]) < 3:
                        same_clause_examples[(a, b)].append(cl)
                    for ka in kw_hits[a][:2]:
                        for kb in kw_hits[b][:2]:
                            kw_collision_pairs[(a, ka, b, kb)] += 1

        results = analyze_aspects(text, hub, model_id)
        if results:
            docs_with_aspect += 1

        pos_set: set[str] = set()
        neg_set: set[str] = set()
        all_set: set[str] = set()
        for r in results:
            aid = r["aspect_id"]
            lid = int(r["label_id"])
            asp_sentiment_counts[aid][lid] += 1
            all_set.add(aid)
            if lid == 2:
                pos_set.add(aid)
            elif lid == 0:
                neg_set.add(aid)

        for aid in all_set:
            doc_aspect_presence[aid] += 1
        for a, b in itertools.combinations(sorted(all_set), 2):
            doc_any_pair[(a, b)] += 1
            if a in pos_set and b in pos_set:
                doc_same_pol_pos[(a, b)] += 1
            if a in neg_set and b in neg_set:
                doc_same_pol_neg[(a, b)] += 1
            if (a in pos_set and b in neg_set) or (a in neg_set and b in pos_set):
                doc_opp_pol[(a, b)] += 1

    elapsed = time.perf_counter() - t0

    lines: list[str] = []
    lines.append("=" * 82)
    lines.append(f"EXPERIMENT 1: 7-ASPECT OVERLAP & CO-OCCURRENCE AUDIT (n={total_docs}, model={model_id}, {elapsed:.1f}s)")
    lines.append("=" * 82)
    lines.append(
        f"Coverage: {docs_with_aspect}/{total_docs} reviews ({docs_with_aspect*100/max(1,total_docs):.1f}%) matched >=1 aspect."
    )
    lines.append(
        f"Multi-aspect single clauses: {clauses_multi_aspect}/{total_clauses} clauses ({clauses_multi_aspect*100/max(1,total_clauses):.1f}%)."
    )
    lines.append("")
    lines.append("1A. Per-Aspect Distribution (review-level mentions & clause polarity):")
    lines.append(f"  {'Aspect':<22} {'Docs':>6} {'Pos(+)':>7} {'Neu(~)':>7} {'Neg(-)':>7}")
    for aid in aspect_ids:
        c = asp_sentiment_counts[aid]
        lines.append(
            f"  {label_vi[aid]:<22} {doc_aspect_presence[aid]:>6} {c[2]:>7} {c[1]:>7} {c[0]:>7}"
        )

    lines.append("")
    lines.append("1B. Top Aspect Pairs — Same-Clause Collisions & Signed Co-Occurrence:")
    lines.append(
        f"  {'Pair (X + Y)':<36} {'Clause':>6} {'[+]&[+]':>7} {'[-]&[-]':>7} {'Opp':>5} {'Jacc':>6} {'maxP(Y|X)':>9}"
    )

    pair_records = []
    for a, b in itertools.combinations(aspect_ids, 2):
        key = (a, b) if a < b else (b, a)
        cl_cnt = same_clause_pairs[key]
        any_cnt = doc_any_pair[key]
        if any_cnt == 0 and cl_cnt == 0:
            continue
        pp = doc_same_pol_pos[key]
        nn = doc_same_pol_neg[key]
        opp = doc_opp_pol[key]
        na, nb = doc_aspect_presence[key[0]], doc_aspect_presence[key[1]]
        union = na + nb - any_cnt
        jacc = any_cnt / union if union > 0 else 0.0
        max_cond = max(any_cnt / na if na else 0.0, any_cnt / nb if nb else 0.0)
        same_pol_ratio = (pp + nn) / max(1, pp + nn + opp)
        pair_records.append({
            "pair": [key[0], key[1]],
            "pair_vi": f"{label_vi[key[0]]} + {label_vi[key[1]]}",
            "same_clause": cl_cnt,
            "pos_pos": pp,
            "neg_neg": nn,
            "opposite": opp,
            "doc_cooccur": any_cnt,
            "jaccard": round(jacc, 3),
            "max_conditional": round(max_cond, 3),
            "same_polarity_ratio": round(same_pol_ratio, 3),
            "examples": same_clause_examples[key],
        })

    pair_records.sort(key=lambda r: (-r["same_clause"], -r["jaccard"]))
    for rec in pair_records[:12]:
        lines.append(
            f"  {rec['pair_vi']:<36} {rec['same_clause']:>6} {rec['pos_pos']:>7} {rec['neg_neg']:>7} "
            f"{rec['opposite']:>5} {rec['jaccard']:>6.3f} {rec['max_conditional']:>9.3f}"
        )

    lines.append("")
    lines.append("1C. Top Keyword-Pair Collisions Inside the SAME Clause:")
    for (a, ka, b, kb), cnt in kw_collision_pairs.most_common(12):
        lines.append(
            f"  [{cnt:>4}x] {label_vi[a]} ('{ka}')  <-->  {label_vi[b]} ('{kb}')"
        )

    lines.append("")
    lines.append("1D. Sample Colliding Clauses (Top 5 Pairs):")
    for rec in pair_records[:5]:
        if not rec["examples"]:
            continue
        lines.append(f"  * {rec['pair_vi']} (same_clause={rec['same_clause']}, max_cond={rec['max_conditional']}):")
        for ex in rec["examples"]:
            lines.append(f"      - \"{ex}\"")

    lines.append("")
    lines.append("1E. Heuristic Merge vs. Keyword-Cleanup Verdict:")
    flagged = False
    for rec in pair_records:
        if rec["max_conditional"] >= 0.45 and rec["same_polarity_ratio"] >= 0.85:
            flagged = True
            lines.append(
                f"  [CONSIDER MERGE] {rec['pair_vi']}: max P(Y|X)={rec['max_conditional']:.2f}, "
                f"same-polarity={rec['same_polarity_ratio']:.2f}, same-clause={rec['same_clause']}"
            )
        elif rec["same_clause"] >= max(10, int(0.02 * total_docs)):
            flagged = True
            lines.append(
                f"  [KEYWORD CLEANUP] {rec['pair_vi']}: high same-clause co-trigger ({rec['same_clause']}) "
                f"but low overall Jaccard ({rec['jaccard']:.2f}) -> likely overlapping keywords rather than identical concepts."
            )
    if not flagged:
        lines.append("  [CLEAN] No aspect pair exceeded the merge threshold (max P(Y|X) >= 0.45 with same-polarity >= 0.85).")

    summary = {
        "n_samples": total_docs,
        "model_id": model_id,
        "coverage_pct": round(docs_with_aspect * 100 / max(1, total_docs), 2),
        "multi_aspect_clause_pct": round(clauses_multi_aspect * 100 / max(1, total_clauses), 2),
        "top_pairs": pair_records[:12],
    }
    return "\n".join(lines), summary


def _aggregate_cloud(
    review_contribs: list[list[tuple[str, float]]],
    *,
    normalize_per_review: bool,
    min_mentions: int = 1,
    top_n: int = 15,
) -> tuple[list[dict[str, Any]], float]:
    """Aggregate positive contributions; returns (top_words, max_single_review_dominance_share)."""
    buckets: dict[str, list[float]] = defaultdict(list)
    review_totals: list[float] = []

    for items in review_contribs:
        pos_items = [(tok, score) for tok, score in items if score > 0]
        if not pos_items:
            continue
        tot = sum(s for _, s in pos_items)
        if tot <= 0:
            continue
        if normalize_per_review:
            pos_items = [(tok, s / tot) for tok, s in pos_items]
            review_totals.append(1.0)
        else:
            review_totals.append(tot)
        for tok, s in pos_items:
            buckets[tok].append(s)

    grand_total = sum(review_totals)
    dominance = (max(review_totals) / grand_total) if grand_total > 0 and review_totals else 0.0

    words = [
        {"token": tok, "sum_score": sum(vals), "mentions": len(vals)}
        for tok, vals in buckets.items()
        if len(vals) >= min_mentions
    ]
    words.sort(key=lambda w: (-w["sum_score"], w["token"]))
    return words[:top_n], dominance


def _jaccard_top(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> float:
    sa = {x["token"] for x in a}
    sb = {x["token"] for x in b}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def run_wordcloud_convergence_experiment(
    samples: list[dict[str, Any]],
    hub: ModelHub,
    model_id: str,
    *,
    sizes: list[int],
    seed: int,
) -> tuple[str, dict[str, Any]]:
    rng = random.Random(seed)
    max_n = max(sizes)
    # Stratified sample biased toward Positive/Negative (like a real lecturer profile) plus available Neutral
    by_gold: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in samples:
        by_gold[row["gold_label"]].append(row)

    pos_pool = rng.sample(by_gold[2], min(len(by_gold[2]), max_n))
    neg_pool = rng.sample(by_gold[0], min(len(by_gold[0]), max_n))
    neu_pool = rng.sample(by_gold[1], min(len(by_gold[1]), min(25, max_n)))

    combined = pos_pool + neg_pool + neu_pool
    rng.shuffle(combined)

    t0 = time.perf_counter()
    by_pred_label: dict[int, list[list[tuple[str, float]]]] = {0: [], 1: [], 2: []}
    for row in combined:
        res = hub.predict_one(row["text"], model_id, top_k=12, explain=True)
        lid = int(res["prediction"]["label_id"])
        toks = []
        for item in (res.get("explanation") or {}).get("contributions") or []:
            tok = normalize_feature_token(item.get("feature", ""))
            if tok:
                toks.append((tok, float(item.get("contribution", 0.0))))
        by_pred_label[lid].append(toks)
    elapsed = time.perf_counter() - t0

    label_names = {2: "Tich cuc (2)", 1: "Trung tinh (1)", 0: "Tieu cuc (0)"}
    lines: list[str] = []
    lines.append("=" * 82)
    lines.append(
        f"EXPERIMENT 2: WORD CLOUD CONVERGENCE & DOMINANCE AUDIT (model={model_id}, evaluated={len(combined)}, {elapsed:.1f}s)"
    )
    lines.append("=" * 82)
    lines.append(
        "Comparing CURRENT raw sum(contrib) vs. PROPOSED per-review L1-normalized sum(contrib / sum_r)."
    )
    lines.append("Metrics: MaxRevShare = share of total weight from the single loudest review (lower = fairer);")
    lines.append("         Singleton%  = % of top-15 tags that appeared only once (lower = better convergence);")
    lines.append("         HalfJacc    = Jaccard overlap between two independent halves of the reviews (higher = more stable).")

    summary_data: dict[str, Any] = {"model_id": model_id, "evaluated": len(combined), "classes": {}}

    for lid in (2, 0, 1):
        docs = by_pred_label[lid]
        lines.append("")
        lines.append(f"--- Class: {label_names[lid]} (available predicted reviews = {len(docs)}) ---")
        if len(docs) < 2:
            lines.append("  Too few predicted samples to measure convergence.")
            continue

        lines.append(
            f"  {'N':>4} | {'[RAW] MaxRev':>12} {'Singl%':>7} {'Top1->Top10':>11} | "
            f"{'[NORM] MaxRev':>13} {'Singl%':>7} {'Top1->Top10':>11}"
        )
        cls_records = []
        for n in sizes:
            if n > len(docs):
                continue
            subset = docs[:n]
            raw_top, raw_dom = _aggregate_cloud(subset, normalize_per_review=False, top_n=15)
            norm_top, norm_dom = _aggregate_cloud(subset, normalize_per_review=True, top_n=15)

            raw_sing = sum(w["mentions"] == 1 for w in raw_top) * 100.0 / max(1, len(raw_top))
            norm_sing = sum(w["mentions"] == 1 for w in norm_top) * 100.0 / max(1, len(norm_top))
            raw_spread = (
                raw_top[0]["sum_score"] / max(1e-9, raw_top[min(9, len(raw_top) - 1)]["sum_score"])
                if raw_top else 0.0
            )
            norm_spread = (
                norm_top[0]["sum_score"] / max(1e-9, norm_top[min(9, len(norm_top) - 1)]["sum_score"])
                if norm_top else 0.0
            )
            lines.append(
                f"  {n:>4} | {raw_dom*100:>11.1f}% {raw_sing:>6.0f}% {raw_spread:>10.2f}x | "
                f"{norm_dom*100:>12.1f}% {norm_sing:>6.0f}% {norm_spread:>10.2f}x"
            )
            cls_records.append({
                "n": n,
                "raw_max_rev_share": round(raw_dom, 4),
                "raw_singleton_pct": round(raw_sing, 1),
                "norm_max_rev_share": round(norm_dom, 4),
                "norm_singleton_pct": round(norm_sing, 1),
            })

        # Split-half stability on full available subset
        mid = len(docs) // 2
        raw_h1, _ = _aggregate_cloud(docs[:mid], normalize_per_review=False, top_n=15)
        raw_h2, _ = _aggregate_cloud(docs[mid : 2 * mid], normalize_per_review=False, top_n=15)
        norm_h1, _ = _aggregate_cloud(docs[:mid], normalize_per_review=True, top_n=15)
        norm_h2, _ = _aggregate_cloud(docs[mid : 2 * mid], normalize_per_review=True, top_n=15)
        raw_jacc = _jaccard_top(raw_h1, raw_h2)
        norm_jacc = _jaccard_top(norm_h1, norm_h2)

        raw_full, _ = _aggregate_cloud(docs, normalize_per_review=False, top_n=10)
        norm_full, _ = _aggregate_cloud(docs, normalize_per_review=True, top_n=10)
        lines.append(
            f"  Split-half Top-15 Jaccard (n={mid} vs {mid}): RAW={raw_jacc:.3f} | NORM={norm_jacc:.3f}"
        )
        lines.append(
            "  Top-8 [RAW ]: " + ", ".join(f"{w['token']}({w['mentions']}x)" for w in raw_full[:8])
        )
        lines.append(
            "  Top-8 [NORM]: " + ", ".join(f"{w['token']}({w['mentions']}x)" for w in norm_full[:8])
        )
        summary_data["classes"][str(lid)] = {
            "count": len(docs),
            "split_half_jaccard_raw": round(raw_jacc, 3),
            "split_half_jaccard_norm": round(norm_jacc, 3),
            "top_raw": [w["token"] for w in raw_full[:10]],
            "top_norm": [w["token"] for w in norm_full[:10]],
            "curve": cls_records,
        }

    return "\n".join(lines), summary_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit aspect overlap & word cloud convergence on UIT-VSFC train (topic=0).")
    parser.add_argument("--aspect-model", default="logreg", help="Model for aspect clause scoring (default: logreg for speed).")
    parser.add_argument("--aspect-samples", type=int, default=2000, help="Number of train lecturer samples (0 = all 8166).")
    parser.add_argument("--wc-models", default="logreg,phobert_weighted", help="Comma-separated models for word cloud test.")
    parser.add_argument("--wc-linear-n", type=int, default=100, help="Max pos/neg samples per class for linear word cloud test.")
    parser.add_argument("--wc-phobert-n", type=int, default=40, help="Max pos/neg samples per class for PhoBERT occlusion test.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hub = ModelHub()
    samples = load_train_lecturer_samples()
    report_blocks: list[str] = []
    json_payload: dict[str, Any] = {"seed": args.seed, "train_lecturer_total": len(samples)}

    aspect_model = args.aspect_model
    if not hub.model_info.get(aspect_model, {}).get("available"):
        aspect_model = next(m for m, i in hub.model_info.items() if i["available"])

    exp1_text, exp1_json = run_aspect_experiment(
        samples, hub, aspect_model, max_samples=args.aspect_samples, seed=args.seed
    )
    report_blocks.append(exp1_text)
    json_payload["experiment_1_aspects"] = exp1_json

    json_payload["experiment_2_wordclouds"] = {}
    for mid in [m.strip() for m in args.wc_models.split(",") if m.strip()]:
        if not hub.model_info.get(mid, {}).get("available"):
            report_blocks.append(f"\n[SKIP] Model '{mid}' unavailable.")
            continue
        is_phobert = mid.startswith("phobert")
        max_n = args.wc_phobert_n if is_phobert else args.wc_linear_n
        sizes = [s for s in (1, 5, 10, 20, 40, 60, 100) if s <= max_n]
        if max_n not in sizes:
            sizes.append(max_n)
        exp2_text, exp2_json = run_wordcloud_convergence_experiment(
            samples, hub, mid, sizes=sizes, seed=args.seed
        )
        report_blocks.append("")
        report_blocks.append(exp2_text)
        json_payload["experiment_2_wordclouds"][mid] = exp2_json

    out_dir = ROOT_DIR / "artifacts" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "demo_aspect_wordcloud_audit.txt"
    json_path = out_dir / "demo_aspect_wordcloud_audit.json"
    full_report = "\n".join(report_blocks) + "\n"
    txt_path.write_text(full_report, encoding="utf-8")
    json_path.write_text(json.dumps(json_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(full_report)
    print(f"[SAVED] {txt_path}")
    print(f"[SAVED] {json_path}")


if __name__ == "__main__":
    main()
