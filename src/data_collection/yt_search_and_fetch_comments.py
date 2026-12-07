import os
import csv
import json
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Set, Optional

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# Default research window in UTC.
DEFAULT_AFTER = "2025-09-09T00:00:00Z"
DEFAULT_BEFORE = "2025-11-08T23:59:59Z"
SKIPPABLE_COMMENT_REASONS = {"commentsDisabled", "videoNotFound"}


def yt_service():
    load_dotenv()
    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise RuntimeError("Set YOUTUBE_API_KEY in the environment or local .env file.")
    return build("youtube", "v3", developerKey=api_key)


def parse_youtube_http_error(error: HttpError) -> Dict[str, Any]:
    status = getattr(getattr(error, "resp", None), "status", None)
    reason = None
    message = None

    raw_content = getattr(error, "content", b"")
    if isinstance(raw_content, bytes):
        content_text = raw_content.decode("utf-8", errors="replace")
    else:
        content_text = str(raw_content)

    try:
        payload = json.loads(content_text)
        err = payload.get("error", {})
        errors = err.get("errors") or []
        if errors:
            reason = errors[0].get("reason")
            message = errors[0].get("message") or err.get("message")
        else:
            message = err.get("message")
    except Exception:
        message = content_text.strip() or None

    return {
        "status": status,
        "reason": reason,
        "message": message,
    }


def raise_for_youtube_http_error(error: HttpError, *, context: str) -> None:
    details = parse_youtube_http_error(error)
    status = details.get("status") or "unknown"
    reason = details.get("reason") or "unknown"

    if reason == "quotaExceeded":
        raise RuntimeError(
            "YouTube API quota has been exceeded for the current key/project. "
            "Wait for quota reset, switch to another key/project, or use the daily workflow with -InputPath."
        ) from None

    raise RuntimeError(
        f"YouTube API error during {context} (status={status}, reason={reason})."
    ) from None


def search_videos(
    service,
    query: str,
    max_results: int,
    relevance_language: str = "en",
    published_after: Optional[str] = None,
    published_before: Optional[str] = None,
    order: Optional[str] = None,
) -> List[str]:
    video_ids = []
    page_token = None

    while True:
        request_kwargs = {
            "part": "id",
            "q": query,
            "type": "video",
            "maxResults": min(50, max_results - len(video_ids)),
            "pageToken": page_token,
            "relevanceLanguage": relevance_language,
            "safeSearch": "none",
            "publishedAfter": published_after,
            "publishedBefore": published_before,
        }
        if order:
            request_kwargs["order"] = order

        req = service.search().list(**request_kwargs)
        try:
            resp = req.execute()
        except HttpError as exc:
            raise_for_youtube_http_error(exc, context=f"video search for query '{query}'")

        for it in resp.get("items", []):
            vid = it.get("id", {}).get("videoId")
            if vid:
                video_ids.append(vid)

        if len(video_ids) >= max_results:
            break

        page_token = resp.get("nextPageToken")
        if not page_token:
            break

        time.sleep(0.05)

    return list(dict.fromkeys(video_ids))


def extract_comment(c: Dict[str, Any]) -> Dict[str, Any]:
    sn = c["snippet"]
    return {
        "comment_id": c["id"],
        "video_id": sn.get("videoId"),
        "text": sn.get("textDisplay") or sn.get("textOriginal"),
        "published_at": sn.get("publishedAt"),
        "like_count": sn.get("likeCount", 0),
    }


def fetch_comments_for_video(service, video_id: str, per_video_cap: int, sleep_s: float) -> List[Dict[str, Any]]:
    out = []
    page_token = None

    while True:
        try:
            req = service.commentThreads().list(
                part="snippet,replies",
                videoId=video_id,
                maxResults=100,
                pageToken=page_token,
                textFormat="plainText",
                order="time",  # najnowsze komentarze; pozniej i tak filtrujemy po published_at
            )
            resp = req.execute()
        except HttpError as exc:
            details = parse_youtube_http_error(exc)
            if details.get("reason") in SKIPPABLE_COMMENT_REASONS:
                break
            raise_for_youtube_http_error(exc, context=f"comment fetch for video {video_id}")

        for it in resp.get("items", []):
            top = it["snippet"]["topLevelComment"]
            out.append(extract_comment(top))

            for r in it.get("replies", {}).get("comments", []):
                out.append(extract_comment(r))

            if len(out) >= per_video_cap:
                return out[:per_video_cap]

        page_token = resp.get("nextPageToken")
        if not page_token:
            break

        if sleep_s > 0:
            time.sleep(sleep_s)

    return out


def load_exclude_ids(path: Optional[str]) -> Set[str]:
    if not path:
        return set()
    if not os.path.exists(path):
        raise RuntimeError(f"--exclude_ids points to a file that does not exist: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def in_time_window(ts: Optional[str], after: Optional[str], before: Optional[str]) -> bool:
    """
    publishedAt/published_at z YouTube sa w ISO-8601 z 'Z', np. 2025-10-01T12:34:56Z
    Takie stringi mozna bezpiecznie porownywac leksykograficznie.
    """
    if not ts:
        return False
    if after and ts < after:
        return False
    if before and ts > before:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_comments", type=int, default=3000)
    ap.add_argument("--videos_per_query", type=int, default=40)
    ap.add_argument("--per_video_cap", type=int, default=250)
    ap.add_argument("--sleep", type=float, default=0.05)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument(
        "--exclude_ids",
        default=None,
        help="Sciezka do txt z comment_id do wykluczenia (1 na linii). Np. pool+gold.",
    )

    # OKRES - domyslnie ten z dokumentacji (60 dni po premierze)
    ap.add_argument("--published_after", default=DEFAULT_AFTER, help="ISO datetime, e.g. 2025-09-09T00:00:00Z")
    ap.add_argument("--published_before", default=DEFAULT_BEFORE, help="ISO datetime, e.g. 2025-11-08T23:59:59Z")

    args = ap.parse_args()

    service = yt_service()
    exclude = load_exclude_ids(args.exclude_ids)

    queries = [
        "iPhone 17 review",
        "iPhone 17 Pro review",
        "iPhone 17 Pro Max review",
        "iPhone 17 hands on",
        "iPhone 17 Pro hands on",
        "iPhone 17 Pro Max hands on",
        "iPhone 17 vs iPhone 16",
        "iPhone 17 unboxing",
        "iPhone 17 camera test",
        "iPhone 17 battery test",
        "iPhone 17 problems",
        "iPhone 17 worth it",
    ]

    all_vids: List[str] = []
    for q in queries:
        all_vids.extend(
            search_videos(
                service,
                q,
                max_results=args.videos_per_query,
                relevance_language=args.lang,
                published_after=args.published_after,
                published_before=args.published_before,
            )
        )

    all_vids = list(dict.fromkeys(all_vids))
    if not all_vids:
        raise RuntimeError(
            "The search returned no videos for this time window. "
            "Increase --videos_per_query, change --lang or widen the publication window."
        )

    rows = []
    seen: Set[str] = set()

    for vid in tqdm(all_vids, desc="Fetching comments"):
        batch = fetch_comments_for_video(service, vid, args.per_video_cap, args.sleep)

        for r in batch:
            cid = str(r.get("comment_id", "")).strip()
            if not cid:
                continue
            if cid in exclude:
                continue
            if cid in seen:
                continue

            if not in_time_window(r.get("published_at"), args.published_after, args.published_before):
                continue

            txt = r.get("text")
            if txt is None:
                continue
            txt = str(txt).replace("\r", " ").replace("\n", " ").strip()
            if len(txt) == 0:
                continue

            r["text"] = txt
            seen.add(cid)
            rows.append(r)

        if len(rows) >= args.target_comments:
            break

    if not rows:
        raise RuntimeError("No comments met the collection filters.")
    df = pd.DataFrame(rows).drop_duplicates(subset=["comment_id"]).head(args.target_comments)

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        args.out_csv,
        index=False,
        encoding="utf-8",
        quoting=csv.QUOTE_MINIMAL,
        escapechar="\\",
    )

    print(
        f"Saved: {args.out_csv} | rows={len(df)} | unique_comment_id={df['comment_id'].nunique()} "
        f"| videos_seen={len(all_vids)} | exclude_ids={len(exclude)} "
        f"| window=[{args.published_after} .. {args.published_before}]"
    )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(2)
