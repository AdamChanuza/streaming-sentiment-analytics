import json
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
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
    df = df[df["target"].eq("iphone")].copy()

    df["text"] = df["text"].fillna("").astype(str)
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()

    valid = {"negative", "neutral", "positive"}
    df = df[df["sentiment"].isin(valid)]
    df = df[df["text"].str.len() > 0]

    return path, df


def main():
    path, df = load_iphone_only()
    X = df["text"].values
    y = df["sentiment"].values

    print("IPHONE_ONLY:", len(df))
    print("SENTIMENT COUNTS:\n", pd.Series(y).value_counts())

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Char n-grams grid (compact but meaningful)
    analyzers = [("char_wb", "char_wb"), ("char", "char")]
    ngrams = [(3, 5), (4, 6), (3, 6)]
    min_dfs = [2, 5]
    max_dfs = [0.9, 0.95]
    sublinear = [True, False]

    models = [
        ("LinearSVC_C0_1", LinearSVC(C=0.1, class_weight="balanced")),
        ("LinearSVC_C0_3", LinearSVC(C=0.3, class_weight="balanced")),
        ("LogReg_C1", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ("LogReg_C0_3", LogisticRegression(max_iter=2000, class_weight="balanced", C=0.3)),
    ]

    results = []
    best = None

    combos = list(itertools.product(analyzers, ngrams, min_dfs, max_dfs, sublinear))
    print("\nTotal configs:", len(combos) * len(models))

    for (an_name, an), ng, min_df, max_df, sublin in combos:
        vec_params = dict(
            analyzer=an,
            ngram_range=ng,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublin,
            norm="l2",
        )

        for model_name, clf in models:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(**vec_params)),
                ("clf", clf),
            ])

            scores = cv_macro_f1(pipe, X, y, cv)
            mean = float(scores.mean())
            std = float(scores.std())

            row = {
                "vectorizer": f"tfidf_{an_name}",
                "vec_params": vec_params,
                "model": model_name,
                "scores": [float(s) for s in scores],
                "mean": mean,
                "std": std,
            }
            results.append(row)

            if best is None or mean > best["mean"]:
                best = row

            print(f"{model_name:<14} {an_name:<7} ng={ng} min_df={min_df} max_df={max_df} sublin={sublin}  mean={mean:.4f} std={std:.4f}")

    out_dir = Path("outputs/runtime/baselines")
    out_dir.mkdir(parents=True, exist_ok=True)

    out_json = out_dir / "exp1_char_ngrams_grid.json"
    out_json.write_text(json.dumps({
        "file": str(path).replace("\\", "/"),
        "sep": ";",
        "iphone_only_rows": int(len(df)),
        "sentiment_counts": pd.Series(y).value_counts().to_dict(),
        "results": results,
        "best": best,
    }, indent=2), encoding="utf-8")

    top = sorted(results, key=lambda r: r["mean"], reverse=True)[:20]
    out_top = out_dir / "exp1_char_ngrams_top20.txt"
    lines = []
    for r in top:
        lines.append(
            f"{r['model']}\tmean={r['mean']:.4f}\tstd={r['std']:.4f}\t{r['vectorizer']}\t{r['vec_params']}"
        )
    out_top.write_text("\n".join(lines), encoding="utf-8")

    print("\nBEST FOUND:")
    print(best["model"], "mean=", best["mean"], "std=", best["std"])
    print(best["vectorizer"], best["vec_params"])
    print("\nSaved:", out_json.as_posix())
    print("Saved:", out_top.as_posix())


if __name__ == "__main__":
    main()