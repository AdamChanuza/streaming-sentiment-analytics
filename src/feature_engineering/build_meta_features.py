import numpy as np
import pandas as pd
from pathlib import Path

IN_PATH = Path(".local/data/intermediate/gold_v5_with_meta.csv")
OUT_PATH = Path(".local/data/processed/gold_v5_with_meta_features.csv")

def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_PATH, engine="python")

    # likeCount -> numeric, braki -> 0
    like = pd.to_numeric(df.get("likeCount"), errors="coerce").fillna(0)
    df["meta_like_log"] = np.log1p(like)

    # daty -> datetime UTC
    df["publishedAt"] = pd.to_datetime(df.get("publishedAt"), errors="coerce", utc=True)
    df["updatedAt"] = pd.to_datetime(df.get("updatedAt"), errors="coerce", utc=True)

    # Measure age relative to the most recent publication in the dataset.
    ref = df["publishedAt"].max()
    age_days = (ref - df["publishedAt"]).dt.total_seconds() / (3600 * 24)
    df["meta_age_days"] = age_days.fillna(age_days.median())

    # czy edytowany
    df["meta_is_edited"] = ((df["updatedAt"] > df["publishedAt"]).fillna(False)).astype(int)

    df.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print("Saved:", OUT_PATH.as_posix())
    print("Added cols: meta_like_log, meta_age_days, meta_is_edited")
    print(df[["meta_like_log", "meta_age_days", "meta_is_edited"]].describe(include="all"))

if __name__ == "__main__":
    main()
