import os
from dotenv import load_dotenv
import time
import math
import requests
import pandas as pd
from pathlib import Path

# ===== CONFIG =====
API_KEY = None

IN_PATH = Path(".local/data/processed/unlabeled_pool_clean.csv")
OUT_PATH = Path(".local/data/intermediate/comment_metadata_unlabeled.csv")
BAD_IDS_PATH = Path(".local/data/intermediate/comment_metadata_unlabeled_unresolved_ids.txt")

BATCH_SIZE = 100
SLEEP = 0.12
# ==================


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def yt_get(url, params):
    try:
        r = requests.get(url, params=params, timeout=30)
    except requests.RequestException:
        raise RuntimeError("YouTube metadata request failed before a response was received.") from None
    if r.status_code != 200:
        return None, r.status_code, "The metadata request returned an HTTP error."
    return r.json(), 200, None


def fetch_comments(comment_ids):
    url = "https://www.googleapis.com/youtube/v3/comments"
    params = {"part": "snippet", "id": ",".join(comment_ids), "key": API_KEY}

    data, status, err = yt_get(url, params)
    if status != 200:
        return None, status, err, comment_ids

    rows = []
    returned = set()

    for item in data.get("items", []):
        cid = item.get("id")
        returned.add(cid)
        sn = item.get("snippet", {}) or {}

        rows.append(
            {
                "comment_id": cid,
                "thread_id": None,
                "top_level_comment_id": None,
                "likeCount": sn.get("likeCount"),
                "publishedAt": sn.get("publishedAt"),
                "updatedAt": sn.get("updatedAt"),
                "source_endpoint": "comments",
            }
        )

    missing = [x for x in comment_ids if x not in returned]
    return rows, 200, None, missing


def fetch_comment_threads(thread_ids):
    url = "https://www.googleapis.com/youtube/v3/commentThreads"
    params = {"part": "snippet", "id": ",".join(thread_ids), "key": API_KEY}

    data, status, err = yt_get(url, params)
    if status != 200:
        return None, status, err, thread_ids

    rows = []
    returned = set()

    for item in data.get("items", []):
        tid = item.get("id")
        returned.add(tid)

        th_sn = item.get("snippet") or {}
        top = th_sn.get("topLevelComment") or {}
        top_sn = top.get("snippet") or {}

        rows.append(
            {
                "comment_id": tid,  # KLUCZ DO MERGE
                "thread_id": tid,
                "top_level_comment_id": top.get("id"),
                "likeCount": top_sn.get("likeCount"),
                "publishedAt": top_sn.get("publishedAt"),
                "updatedAt": top_sn.get("updatedAt"),
                "source_endpoint": "commentThreads",
            }
        )

    missing = [x for x in thread_ids if x not in returned]
    return rows, 200, None, missing


def fetch_mixed_batch(ids):
    rows, status, err, missing = fetch_comments(ids)
    if status == 200:
        return rows, missing

    if status == 400 and len(ids) > 1:
        thr_rows, thr_status, thr_err, thr_missing = fetch_comment_threads(ids)
        if thr_status == 200:
            return thr_rows, thr_missing

        mid = len(ids) // 2
        left_rows, left_bad = fetch_mixed_batch(ids[:mid])
        right_rows, right_bad = fetch_mixed_batch(ids[mid:])
        return (left_rows or []) + (right_rows or []), (left_bad or []) + (right_bad or [])

    if status == 400 and len(ids) == 1:
        thr_rows, thr_status, thr_err, thr_missing = fetch_comment_threads(ids)
        if thr_status == 200:
            return thr_rows, thr_missing
        return [], [ids[0]]

    raise RuntimeError(f"HTTP {status}: {err}")


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    global API_KEY
    load_dotenv()
    API_KEY = os.getenv("YOUTUBE_API_KEY")
    if not API_KEY:
        raise SystemExit("Set YOUTUBE_API_KEY in the environment or in a local .env file.")
    df = pd.read_csv(IN_PATH)
    ids = df["comment_id"].dropna().astype(str).map(lambda x: x.strip())
    ids = ids[ids != ""].unique().tolist()

    print("Input file:", IN_PATH.as_posix())
    print("Unique ids:", len(ids))

    all_rows = []
    unresolved = []

    total_batches = math.ceil(len(ids) / BATCH_SIZE)

    for bi, batch in enumerate(chunks(ids, BATCH_SIZE), 1):
        time.sleep(SLEEP)
        rows, bad = fetch_mixed_batch(batch)
        all_rows.extend(rows)
        unresolved.extend(bad)

        print(
            f"Batch {bi}/{total_batches}: requested={len(batch)} "
            f"returned={len(rows)} total_rows={len(all_rows)} unresolved={len(set(unresolved))}"
        )

    meta = pd.DataFrame(all_rows).drop_duplicates(subset=["comment_id"])
    meta.to_csv(OUT_PATH, index=False, encoding="utf-8")

    if unresolved:
        BAD_IDS_PATH.write_text("\n".join(sorted(set(unresolved))), encoding="utf-8")

    print("\nSaved:", OUT_PATH.as_posix())
    print("Metadata rows:", len(meta))
    print("Unresolved ids:", len(set(unresolved)))
    if unresolved:
        print("Unresolved saved to:", BAD_IDS_PATH.as_posix())


if __name__ == "__main__":
    main()