import re
import os
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNLABELED = PROJECT_ROOT / ".local" / "data" / "processed" / "unlabeled_pool.csv"
LABELED = PROJECT_ROOT / ".local" / "data" / "annotated" / "gold_v4_annotation.csv"
OUT = PROJECT_ROOT / ".local" / "data" / "processed" / "batch_to_annotate_mix600.csv"

RANDOM_STATE = 42
N_SRS = 200
N_TOPIC = 200
N_ACTIVE = 200


def ensure_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x)


def read_csv_auto(path: Path) -> pd.DataFrame:
    # Infer the separator for comma- and semicolon-delimited input.
    return pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")


def main():
    if not UNLABELED.exists():
        raise FileNotFoundError(f"Missing unlabeled pool: {UNLABELED}")

    if not LABELED.exists():
        raise FileNotFoundError(f"Missing annotation file: {LABELED}")

    pool = read_csv_auto(UNLABELED)

    text_col = next((c for c in ["text", "clean_text", "comment_text"] if c in pool.columns), None)
    if text_col is None:
        raise ValueError(f"unlabeled_pool: brak kolumny z tekstem. Kolumny: {pool.columns.tolist()}")

    id_col = "comment_id" if "comment_id" in pool.columns else pool.columns[0]

    pool = pool[[id_col, text_col]].copy()
    pool.columns = ["comment_id", "text"]
    pool["text"] = pool["text"].map(ensure_text)

    lab = pd.read_csv(LABELED, encoding="utf-8-sig", sep=";", engine="python")
    if "comment_id" not in lab.columns:
        raise ValueError(f"gold_v4_annotation: missing comment_id. Columns: {lab.columns.tolist()}")

    labeled_ids = set(lab["comment_id"].astype(str).tolist())

    pool = pool[~pool["comment_id"].astype(str).isin(labeled_ids)].copy()
    pool = pool.drop_duplicates(subset=["comment_id"]).reset_index(drop=True)

    # 1) SRS
    srs = pool.sample(n=min(N_SRS, len(pool)), random_state=RANDOM_STATE)

    # 2) Topic-constrained random
    topic_pat = re.compile(
        r"\b(iphone|i[\s-]?phone|17|17\s*pro|max|pro\s*max|air|camera|battery|batt|price|upgrade|screen|display|chip|a\d{2})\b",
        re.I
    )
    topic_pool = pool[pool["text"].str.contains(topic_pat, na=False)].copy()
    topic = topic_pool.sample(n=min(N_TOPIC, len(topic_pool)), random_state=RANDOM_STATE + 1) if len(topic_pool) else pool.sample(
        n=min(N_TOPIC, len(pool)), random_state=RANDOM_STATE + 1
    )

    # 3) Select examples with the lowest margin on the in-scope model.
    iphone = lab[(lab.get("target", "") == "iphone") & (lab.get("sentiment", "").isin(["negative", "neutral", "positive"]))].copy()

    if "text" not in iphone.columns:
        raise ValueError("Uncertainty sampling needs a text column in the annotated dataset.")

    if len(iphone) < 200:
        # Fall back when there are too few examples to fit the classifier.
        active = topic_pool.sample(n=min(N_ACTIVE, len(topic_pool)), random_state=RANDOM_STATE + 2) if len(topic_pool) else pool.sample(
            n=min(N_ACTIVE, len(pool)), random_state=RANDOM_STATE + 2
        )
        active = active.copy()
        active["score_uncertainty"] = np.nan
    else:
        X_train = iphone["text"].map(ensure_text).values
        y_train = iphone["sentiment"].values

        model = Pipeline(steps=[
            ("tfidf", TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("lr", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
        ])
        model.fit(X_train, y_train)

        # Estimate uncertainty on a bounded candidate pool.
        cand_base = topic_pool if len(topic_pool) else pool
        cand = cand_base.sample(n=min(5000, len(cand_base)), random_state=RANDOM_STATE + 3).copy()

        proba = model.predict_proba(cand["text"].values)
        proba_sorted = np.sort(proba, axis=1)
        margin = proba_sorted[:, -1] - proba_sorted[:, -2]
        cand["score_uncertainty"] = -margin
        active = cand.sort_values("score_uncertainty", ascending=False).head(min(N_ACTIVE, len(cand)))

    mix = pd.concat([srs, topic, active], ignore_index=True)
    mix = mix.drop_duplicates(subset=["comment_id"]).copy()

    # Annotation fields.
    mix["target"] = ""
    mix["sentiment"] = ""
    mix["confidence"] = ""
    mix["notes"] = ""

    # Export semicolon-delimited annotation files.
    mix.to_csv(OUT, index=False, encoding="utf-8-sig", sep=";")

    print("Saved:", OUT)
    print("Rows:", len(mix))
    print("Pool (after removing labeled):", len(pool))
    print("Topic pool size:", len(topic_pool))


if __name__ == "__main__":
    main()