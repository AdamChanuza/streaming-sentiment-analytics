import json
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score


def cv_macro_f1(pipe, X, y, cv):
    scores = []
    for tr, te in cv.split(X, y):
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        scores.append(f1_score(y[te], pred, average="macro"))
    return np.array(scores)


def load_iphone_only():
    path = Path(".local/data/annotated/gold_v5_annotation.csv")
    df = pd.read_csv(path, sep=";", engine="python")

    df["target"] = df["target"].astype(str).str.lower().str.strip()
    iph = df[df["target"].eq("iphone")].copy()

    iph["text"] = iph["text"].fillna("").astype(str)
    iph["sentiment"] = iph["sentiment"].astype(str).str.lower().str.strip()

    valid = {"negative", "neutral", "positive"}
    iph = iph[iph["sentiment"].isin(valid)]
    iph = iph[iph["text"].str.len() > 0]

    return path, iph


def main():
    path, iph = load_iphone_only()
    X = iph["text"].values
    y = iph["sentiment"].values

    print("IPHONE_ONLY:", len(iph))
    print("SENTIMENT COUNTS:\n", pd.Series(y).value_counts())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid = {
        "ngram_range": [(1, 2), (1, 3)],
        "min_df": [1, 2, 5],
        "max_df": [0.85, 0.90, 0.95],
        "sublinear_tf": [True, False],
        "norm": ["l2"],
    }

    combos = list(itertools.product(
        grid["ngram_range"],
        grid["min_df"],
        grid["max_df"],
        grid["sublinear_tf"],
        grid["norm"],
    ))

    print(f"\nTotal TF-IDF configs: {len(combos)}")

    models = [
        ("LogReg_C1", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ("LogReg_C0_3", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3)),
        ("LinearSVC_C0_1", LinearSVC(C=0.1, class_weight="balanced")),
    ]

    results = []
    best = None

    for (ng, min_df, max_df, sublin, norm) in combos:
        tfidf_params = {
            "ngram_range": ng,
            "min_df": min_df,
            "max_df": max_df,
            "sublinear_tf": sublin,
            "norm": norm,
        }

        for model_name, clf in models:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", clf),
            ])

            scores = cv_macro_f1(pipe, X, y, cv)
            mean = float(scores.mean())
            std = float(scores.std())

            row = {
                "model": model_name,
                "tfidf": tfidf_params,
                "scores": [float(s) for s in scores],
                "mean": mean,
                "std": std,
            }
            results.append(row)

            if best is None or mean > best["mean"]:
                best = row

            print(f"{model_name:<12} tfidf={tfidf_params} mean={mean:.4f} std={std:.4f}")

    out_dir = Path("outputs/runtime/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_json = out_dir / "tuning_gold_v5_tfidf_grid.json"
    out_json.write_text(json.dumps({
        "file": str(path).replace("\\", "/"),
        "sep": ";",
        "iphone_only_rows": int(len(iph)),
        "sentiment_counts": pd.Series(y).value_counts().to_dict(),
        "grid": grid,
        "results": results,
        "best": best,
    }, indent=2), encoding="utf-8")

    # also save top-20 to a compact CSV-like text
    results_sorted = sorted(results, key=lambda r: r["mean"], reverse=True)[:20]
    out_top = out_dir / "tuning_gold_v5_tfidf_grid_top20.txt"
    lines = []
    for r in results_sorted:
        lines.append(f"{r['model']}\tmean={r['mean']:.4f}\tstd={r['std']:.4f}\ttfidf={r['tfidf']}")
    out_top.write_text("\n".join(lines), encoding="utf-8")

    print("\nBEST FOUND:")
    print(best["model"], "mean=", best["mean"], "std=", best["std"], "tfidf=", best["tfidf"])
    print("\nSaved:", out_json.as_posix())
    print("Saved:", out_top.as_posix())


if __name__ == "__main__":
    main()