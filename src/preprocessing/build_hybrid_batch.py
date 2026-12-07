import os
import re
import argparse
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# Keywords for topic-constrained sampling.
TOPIC_KEYWORDS = [
    # Product variants
    "iphone 17", "17 pro", "17 pro max", "iphone17", "pro max", "pro",
    # Product features
    "camera", "photo", "video", "battery", "charging", "usb", "usbc", "usb-c",
    "screen", "display", "120hz", "promotion", "nits", "brightness",
    "chip", "a19", "a18", "performance", "benchmark", "fps",
    "price", "cost", "worth", "upgrade",
    "ios", "update", "bug",
    "heat", "overheat", "thermal",
]


def normalize_text(s: str) -> str:
    s = str(s)
    s = s.replace("\r", " ").replace("\n", " ").strip()
    return s


def keyword_mask(series: pd.Series) -> pd.Series:
    # case-insensitive simple contains any keyword
    s = series.str.lower()
    mask = pd.Series(False, index=series.index)
    for kw in TOPIC_KEYWORDS:
        mask = mask | s.str.contains(re.escape(kw.lower()), na=False)
    return mask


def ensure_annotation_columns(df: pd.DataFrame) -> pd.DataFrame:
    # standard template for annotation
    out = df.copy()
    out["manual_label"] = ""
    out["confidence"] = ""
    out["notes"] = ""
    return out[["comment_id", "text", "manual_label", "confidence", "notes"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=".local/data/processed/unlabeled_pool.csv")
    ap.add_argument("--gold", default=".local/data/annotated/gold_v4_annotation.csv")
    ap.add_argument("--gold_sep", default=";")
    ap.add_argument("--gold_encoding", default="utf-8-sig")

    ap.add_argument("--n_total", type=int, default=600)
    ap.add_argument("--n_random", type=int, default=200)
    ap.add_argument("--n_topic", type=int, default=200)
    ap.add_argument("--n_uncertain", type=int, default=200)

    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--out_dir", default=".local/data/processed")
    ap.add_argument("--prefix", default="batch_hybrid_v1")
    args = ap.parse_args()

    np.random.seed(args.seed)

    # --- sanity: proportions ---
    if args.n_random + args.n_topic + args.n_uncertain != args.n_total:
        raise RuntimeError("The three sample sizes must sum to n_total.")

    # --- load pool ---
    pool = pd.read_csv(args.pool, encoding="utf-8")
    if not {"comment_id", "text"}.issubset(pool.columns):
        raise RuntimeError("The unlabeled pool must contain comment_id and text columns.")

    pool["comment_id"] = pool["comment_id"].astype(str)
    pool["text"] = pool["text"].astype(str).map(normalize_text)

    # --- load gold ---
    gold = pd.read_csv(args.gold, sep=args.gold_sep, encoding=args.gold_encoding)
    if "comment_id" not in gold.columns:
        raise RuntimeError("The annotated dataset must contain comment_id.")

    gold_ids = set(gold["comment_id"].astype(str))

    # exclude gold from pool (safety)
    pool = pool[~pool["comment_id"].isin(gold_ids)].copy()
    pool = pool.drop_duplicates(subset=["comment_id"])
    pool = pool[pool["text"].str.len() > 0].copy()

    # 1) SRS random sample
    srs = pool.sample(n=min(args.n_random, len(pool)), random_state=args.seed).copy()

    # 2) topic-constrained sample
    topic_pool = pool[keyword_mask(pool["text"])].copy()
    topic = topic_pool.sample(n=min(args.n_topic, len(topic_pool)), random_state=args.seed + 1).copy()

    # 3) uncertainty sampling (needs model trained on gold)
    # Expect gold has columns target & sentiment OR at least sentiment.
    # We'll try to build y from 'sentiment' if present; if not -> error.
    if "sentiment" not in gold.columns:
        raise RuntimeError("The annotated dataset must contain sentiment for uncertainty sampling.")

    # Train the uncertainty sampler on in-scope annotations.
    if "target" in gold.columns:
        gold_train = gold[gold["target"].astype(str).str.lower() == "iphone"].copy()
    else:
        gold_train = gold.copy()

    gold_train = gold_train.dropna(subset=["sentiment", "text"]).copy()
    gold_train["text"] = gold_train["text"].astype(str).map(normalize_text)

    # map labels to strings
    y = gold_train["sentiment"].astype(str).str.lower()

    # basic vectorizer + logistic regression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95)
    X = vec.fit_transform(gold_train["text"])

    clf = LogisticRegression(max_iter=2000, n_jobs=None)
    clf.fit(X, y)

    # score pool with margin (small = uncertain)
    Xp = vec.transform(pool["text"])
    proba = clf.predict_proba(Xp)

    # margin between top1 and top2
    part = np.partition(-proba, 1, axis=1)  # negative for descending
    top1 = -part[:, 0]
    top2 = -part[:, 1]
    margin = top1 - top2

    pool_scored = pool.copy()
    pool_scored["margin"] = margin

    # take lowest margins, but exclude those already in srs/topic to keep diversity
    already = set(srs["comment_id"]) | set(topic["comment_id"])
    cand = pool_scored[~pool_scored["comment_id"].isin(already)].copy()
    cand = cand.sort_values("margin", ascending=True)

    uncertain = cand.head(args.n_uncertain).drop(columns=["margin"]).copy()

    # --- export ---
    os.makedirs(args.out_dir, exist_ok=True)

    srs_out = ensure_annotation_columns(srs)
    topic_out = ensure_annotation_columns(topic)
    uncertain_out = ensure_annotation_columns(uncertain)

    # combined, dedup as final safeguard
    combined = pd.concat([srs_out, topic_out, uncertain_out], ignore_index=True)
    combined = combined.drop_duplicates(subset=["comment_id"])

    # if any shortage due to dedup, top up with random from remaining pool
    missing = args.n_total - len(combined)
    if missing > 0:
        used = set(combined["comment_id"])
        topup = pool[~pool["comment_id"].isin(used)].sample(
            n=min(missing, len(pool) - len(used)),
            random_state=args.seed + 99,
        )
        topup_out = ensure_annotation_columns(topup)
        combined = pd.concat([combined, topup_out], ignore_index=True).drop_duplicates(subset=["comment_id"])

    # truncate to n_total (stable)
    combined = combined.head(args.n_total)

    srs_path = os.path.join(args.out_dir, f"{args.prefix}_srs.csv")
    topic_path = os.path.join(args.out_dir, f"{args.prefix}_topic.csv")
    unc_path = os.path.join(args.out_dir, f"{args.prefix}_uncertain.csv")
    comb_path = os.path.join(args.out_dir, f"{args.prefix}_combined.csv")

    srs_out.to_csv(srs_path, index=False, encoding="utf-8")
    topic_out.to_csv(topic_path, index=False, encoding="utf-8")
    uncertain_out.to_csv(unc_path, index=False, encoding="utf-8")
    combined.to_csv(comb_path, index=False, encoding="utf-8")

    print("=== HYBRID BATCH SUMMARY ===")
    print(f"pool_rows(after_gold_excl): {len(pool)}")
    print(f"srs_rows: {len(srs_out)} -> {srs_path}")
    print(f"topic_pool_rows: {len(topic_pool)}")
    print(f"topic_rows: {len(topic_out)} -> {topic_path}")
    print(f"uncertain_rows: {len(uncertain_out)} -> {unc_path}")
    print(f"combined_rows(final): {len(combined)} -> {comb_path}")


if __name__ == "__main__":
    main()