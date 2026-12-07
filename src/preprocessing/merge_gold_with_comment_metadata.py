import pandas as pd
from pathlib import Path

GOLD_PATH = Path(".local/data/annotated/gold_v5_annotation.csv")
META_PATH = Path(".local/data/intermediate/comment_metadata.csv")
OUT_PATH = Path(".local/data/intermediate/gold_v5_with_meta.csv")


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    gold = pd.read_csv(GOLD_PATH, sep=";", engine="python")
    meta = pd.read_csv(META_PATH)

    # clean keys
    gold["comment_id"] = gold["comment_id"].astype(str).str.strip()
    meta["comment_id"] = meta["comment_id"].astype(str).str.strip()

    if "thread_id" in meta.columns:
        meta["thread_id"] = meta["thread_id"].astype("string").str.strip()

    # 1) podstawowy merge po comment_id
    merged = gold.merge(meta, on="comment_id", how="left", suffixes=("", "_meta"))

    # Convert like counts to numbers for feature engineering.
    if "likeCount" in merged.columns:
        merged["likeCount"] = pd.to_numeric(merged["likeCount"], errors="coerce")

    # Fall back to the thread identifier for unmatched comments.
    if "thread_id" in meta.columns and "likeCount" in merged.columns:
        meta_thr = meta.dropna(subset=["thread_id"]).copy()
        meta_thr["thread_id"] = meta_thr["thread_id"].astype("string").str.strip()

        missing_mask = merged["likeCount"].isna()
        if missing_mask.any():
            miss_idx = merged.index[missing_mask]

            # Keep the gold fields before the second join.
            gold_missing = merged.loc[miss_idx, gold.columns.tolist()].copy()
            gold_missing = gold_missing.rename(columns={"comment_id": "thread_id"})
            gold_missing["thread_id"] = gold_missing["thread_id"].astype("string").str.strip()

            recovered = gold_missing.merge(meta_thr, on="thread_id", how="left")

            # Align recovered rows to the original row indices.
            recovered.index = miss_idx

            # Fill gaps from the thread-level match.
            for col in ["likeCount", "publishedAt", "updatedAt", "source_endpoint"]:
                if col in recovered.columns:
                    if col not in merged.columns:
                        merged[col] = pd.NA
                    merged.loc[miss_idx, col] = merged.loc[miss_idx, col].combine_first(recovered[col])
            # Preserve the input thread ID and record the match separately.
            if "thread_id_meta_from_thread" not in merged.columns:
                merged["thread_id_meta_from_thread"] = pd.Series([pd.NA] * len(merged), dtype="string")
            merged.loc[miss_idx, "thread_id_meta_from_thread"] = recovered["thread_id"].astype("string")

            # Preserve the resolved comment ID in its own field.
            if "comment_id_meta_from_thread" not in merged.columns:
                merged["comment_id_meta_from_thread"] = pd.Series([pd.NA] * len(merged), dtype="string")
            # Keep the resolved top-level comment ID for diagnostics.
            if "comment_id" in recovered.columns:
                merged.loc[miss_idx, "comment_id_meta_from_thread"] = recovered["comment_id"].astype("string")

    # parse daty
    for col in ["publishedAt", "updatedAt"]:
        if col in merged.columns:
            merged[col] = pd.to_datetime(merged[col], errors="coerce", utc=True)

    merged.to_csv(OUT_PATH, index=False, encoding="utf-8")

    print("Saved:", OUT_PATH.as_posix())
    print("Rows:", len(merged))
    print("Cols:", merged.columns.tolist())

    if "likeCount" in merged.columns:
        miss = merged["likeCount"].isna().sum()
        print("Missing likeCount:", miss)
        print("\nlikeCount describe:\n", merged["likeCount"].fillna(0).describe())


if __name__ == "__main__":
    main()


