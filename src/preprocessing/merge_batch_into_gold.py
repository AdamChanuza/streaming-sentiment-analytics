from pathlib import Path
import argparse
import pandas as pd


REQUIRED_BATCH_COLS = {"comment_id", "text", "target", "sentiment", "confidence", "notes"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold_in", required=True)
    ap.add_argument("--batch_in", required=True)
    ap.add_argument("--gold_out", required=True)
    ap.add_argument("--gold_sep", default=";")
    ap.add_argument("--gold_encoding", default="utf-8-sig")
    ap.add_argument("--batch_sep", default=";")
    ap.add_argument("--batch_encoding", default="utf-8")
    args = ap.parse_args()

    gold = pd.read_csv(args.gold_in, sep=args.gold_sep, encoding=args.gold_encoding, dtype=str).fillna("")
    batch = pd.read_csv(args.batch_in, sep=args.batch_sep, encoding=args.batch_encoding, dtype=str).fillna("")

    missing = REQUIRED_BATCH_COLS - set(batch.columns)
    if missing:
        raise RuntimeError(f"The annotation batch is missing required columns: {sorted(missing)}")

    # normalize fields
    for c in REQUIRED_BATCH_COLS:
        batch[c] = batch[c].astype(str)

    batch["comment_id"] = batch["comment_id"].str.strip()
    batch["text"] = batch["text"].str.replace("\r", " ").str.replace("\n", " ").str.strip()
    batch["target"] = batch["target"].str.strip().str.lower()
    batch["sentiment"] = batch["sentiment"].str.strip().str.lower()
    batch["confidence"] = batch["confidence"].str.strip()

    # validate target
    bad_target = int((~batch["target"].isin(["iphone", "other"])).sum())
    if bad_target > 0:
        raise RuntimeError(f"The batch contains {bad_target} invalid target values. Allowed values: iphone and other.")

    iphone = batch[batch["target"] == "iphone"].copy()

    # Only in-scope rows require sentiment and confidence.
    bad_sent = int((~iphone["sentiment"].isin(["positive", "neutral", "negative"])).sum())
    if bad_sent > 0:
        raise RuntimeError(f"{bad_sent} iPhone rows lack a valid sentiment label.")

    def conf_ok(s: str) -> bool:
        try:
            x = float(str(s).replace(",", "."))
            return 0.0 <= x <= 1.0
        except ValueError:
            return False

    bad_conf = int((~iphone["confidence"].map(conf_ok)).sum())
    if bad_conf > 0:
        raise RuntimeError(f"{bad_conf} iPhone rows have confidence outside the 0–1 range.")

    # align columns
    if "comment_id" not in gold.columns:
        raise RuntimeError("The input gold dataset is missing comment_id.")

    for col in batch.columns:
        if col not in gold.columns:
            gold[col] = ""
    for col in gold.columns:
        if col not in batch.columns:
            batch[col] = ""

    batch = batch[gold.columns]

    merged = pd.concat([gold, batch], ignore_index=True)

    # dedupe by comment_id: keep last (batch wins)
    merged["comment_id"] = merged["comment_id"].astype(str).str.strip()
    merged = merged.drop_duplicates(subset=["comment_id"], keep="last")

    Path(args.gold_out).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.gold_out, sep=args.gold_sep, index=False, encoding=args.gold_encoding)

    print("=== GOLD MERGE SUMMARY ===")
    print(f"gold_in_rows: {len(gold)}")
    print(f"batch_rows: {len(batch)}")
    print(f"gold_out_rows: {len(merged)}")
    print(f"Saved: {args.gold_out}")


if __name__ == "__main__":
    main()