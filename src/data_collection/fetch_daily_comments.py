from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from googleapiclient.errors import HttpError

from yt_search_and_fetch_comments import (
    in_time_window,
    load_exclude_ids,
    parse_youtube_http_error,
    raise_for_youtube_http_error,
    search_videos,
    yt_service,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOPIC = 'iphone_17'
DEFAULT_QUERIES = [
    'iphone 17',
    'iphone 17 review',
    'iphone 17 pro review',
    'iphone 17 pro max review',
    'iphone 17 hands on',
    'iphone 17 pro hands on',
    'iphone 17 pro max hands on',
    'iphone 17 vs iphone 16',
    'iphone 17 unboxing',
    'iphone 17 camera test',
    'iphone 17 battery test',
    'iphone 17 problems',
    'iphone 17 worth it',
    'iphone 17 launch',
    'iphone 17 announcement',
    'apple event iphone 17',
    'apple keynote iphone 17',
    'apple september event iphone 17',
    'apple event 2025 iphone 17',
]
AUTO_VIDEO_SEARCH_DAYS_BACK = 90
AUTO_VIDEO_SEARCH_DAYS_FORWARD = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch YouTube comments for one day or a date range and save them as JSONL.'
    )
    parser.add_argument('--date', help='Single target date in YYYY-MM-DD format.')
    parser.add_argument('--start-date', help='Range start date in YYYY-MM-DD format.')
    parser.add_argument('--end-date', help='Range end date in YYYY-MM-DD format.')
    parser.add_argument('--output', required=True, help='Output JSONL path.')
    parser.add_argument('--query', default=None, help='Optional single query override.')
    parser.add_argument('--topic', default=DEFAULT_TOPIC, help='Topic label stored in output rows.')
    parser.add_argument('--max-comments', type=int, default=500, help='Maximum comments to save.')
    parser.add_argument('--videos-per-query', type=int, default=25, help='Candidate videos fetched per query and per search strategy.')
    parser.add_argument('--per-video-cap', type=int, default=200, help='Maximum comments fetched per video.')
    parser.add_argument('--sleep', type=float, default=0.05, help='Sleep between API pages.')
    parser.add_argument('--lang', default='en', help='YouTube relevance language for video search.')
    parser.add_argument(
        '--exclude-ids',
        default=None,
        help='Optional txt file with comment_id values to exclude (one id per line).',
    )
    parser.add_argument(
        '--days-back',
        type=int,
        default=None,
        help='Optional video search window start relative to selected day/range. Final comment filter still uses the exact requested day or range.',
    )
    parser.add_argument(
        '--days-forward',
        type=int,
        default=None,
        help='Optional video search window end relative to selected day/range. Final comment filter still uses the exact requested day or range.',
    )
    args = parser.parse_args()

    if args.date and (args.start_date or args.end_date):
        parser.error('Use either --date or --start-date/--end-date, not both.')
    if not args.date and not (args.start_date and args.end_date):
        parser.error('Provide --date or both --start-date and --end-date.')
    if (args.start_date and not args.end_date) or (args.end_date and not args.start_date):
        parser.error('Provide both --start-date and --end-date for range mode.')
    if args.videos_per_query <= 0:
        parser.error('--videos-per-query must be greater than 0.')
    if args.per_video_cap <= 0:
        parser.error('--per-video-cap must be greater than 0.')
    if args.max_comments <= 0:
        parser.error('--max-comments must be greater than 0.')
    if args.days_back is not None and args.days_back < 0:
        parser.error('--days-back must be greater than or equal to 0.')
    if args.days_forward is not None and args.days_forward < 0:
        parser.error('--days-forward must be greater than or equal to 0.')

    return args


def parse_iso_date(value: str) -> datetime:
    return datetime.strptime(value, '%Y-%m-%d').replace(tzinfo=timezone.utc)


def to_yt_ts(dt: datetime) -> str:
    return dt.strftime('%Y-%m-%dT%H:%M:%SZ')


def resolve_requested_window(args: argparse.Namespace) -> dict[str, Any]:
    if args.date:
        start_dt = parse_iso_date(args.date).replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = start_dt + timedelta(days=1) - timedelta(seconds=1)
        label = args.date
        day_count = 1
    else:
        start_day = parse_iso_date(args.start_date)
        end_day = parse_iso_date(args.end_date)
        if start_day > end_day:
            raise ValueError('--start-date must be earlier than or equal to --end-date.')
        start_dt = start_day.replace(hour=0, minute=0, second=0, microsecond=0)
        end_dt = end_day.replace(hour=23, minute=59, second=59, microsecond=0)
        label = f'{args.start_date}_to_{args.end_date}'
        day_count = (end_day - start_day).days + 1

    return {
        'start_dt': start_dt,
        'end_dt': end_dt,
        'comment_after': to_yt_ts(start_dt),
        'comment_before': to_yt_ts(end_dt),
        'label': label,
        'day_count': day_count,
    }


def resolve_video_search_window(start_dt: datetime, end_dt: datetime, days_back: int | None, days_forward: int | None) -> tuple[str | None, str | None]:
    if days_back is None and days_forward is None:
        return None, None

    video_start = start_dt - timedelta(days=days_back or 0)
    video_end = end_dt + timedelta(days=days_forward or 0)
    return to_yt_ts(video_start), to_yt_ts(video_end)


def build_search_strategies(window: dict[str, Any], args: argparse.Namespace) -> list[dict[str, str | None]]:
    comment_before = window['comment_before']
    auto_days_back = AUTO_VIDEO_SEARCH_DAYS_BACK if args.days_back is None else args.days_back
    auto_days_forward = AUTO_VIDEO_SEARCH_DAYS_FORWARD if args.days_forward is None else args.days_forward
    local_after, local_before = resolve_video_search_window(
        window['start_dt'],
        window['end_dt'],
        auto_days_back,
        auto_days_forward,
    )

    raw_strategies = [
        {
            'name': 'relevance_until_window_end',
            'published_after': None,
            'published_before': comment_before,
            'order': None,
        },
        {
            'name': 'recent_until_window_end',
            'published_after': None,
            'published_before': comment_before,
            'order': 'date',
        },
        {
            'name': f'local_window_{auto_days_back}d_back_{auto_days_forward}d_forward',
            'published_after': local_after,
            'published_before': local_before,
            'order': 'date',
        },
    ]

    seen_keys: set[tuple[str | None, str | None, str | None]] = set()
    strategies: list[dict[str, str | None]] = []
    for strategy in raw_strategies:
        key = (strategy['published_after'], strategy['published_before'], strategy['order'])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        strategies.append(strategy)

    return strategies


def normalize_text(value: Any) -> str:
    if value is None:
        return ''
    return str(value).replace('\r', ' ').replace('\n', ' ').strip()


def extract_comment(comment: dict[str, Any], fallback_video_id: str) -> dict[str, Any]:
    snippet = comment['snippet']
    return {
        'comment_id': comment['id'],
        'video_id': snippet.get('videoId') or fallback_video_id,
        'author': snippet.get('authorDisplayName'),
        'text': snippet.get('textDisplay') or snippet.get('textOriginal'),
        'published_at': snippet.get('publishedAt'),
        'like_count': snippet.get('likeCount', 0),
    }


def fetch_comments_for_video_extended(service, video_id: str, per_video_cap: int, sleep_s: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    page_token = None

    while True:
        try:
            request = service.commentThreads().list(
                part='snippet,replies',
                videoId=video_id,
                maxResults=100,
                pageToken=page_token,
                textFormat='plainText',
                order='time',
            )
            response = request.execute()
        except HttpError as exc:
            details = parse_youtube_http_error(exc)
            if details.get('reason') in {'commentsDisabled', 'videoNotFound'}:
                break
            raise_for_youtube_http_error(exc, context=f'comment fetch for video {video_id}')

        for item in response.get('items', []):
            top = item['snippet']['topLevelComment']
            rows.append(extract_comment(top, fallback_video_id=video_id))

            for reply in item.get('replies', {}).get('comments', []):
                rows.append(extract_comment(reply, fallback_video_id=video_id))

            if len(rows) >= per_video_cap:
                return rows[:per_video_cap]

        page_token = response.get('nextPageToken')
        if not page_token:
            break
        if sleep_s > 0:
            time.sleep(sleep_s)

    return rows[:per_video_cap]


def build_output_row(raw: dict[str, Any], *, topic: str, query: str, ingested_at: str) -> dict[str, Any]:
    return {
        'topic': topic,
        'query': query,
        'ingested_at': ingested_at,
        'video_id': raw.get('video_id'),
        'comment_id': raw.get('comment_id'),
        'author': raw.get('author'),
        'published_at': raw.get('published_at'),
        'like_count': raw.get('like_count', 0),
        'text': normalize_text(raw.get('text')),
    }


def main() -> None:
    args = parse_args()
    window = resolve_requested_window(args)
    search_strategies = build_search_strategies(window, args)

    load_dotenv(ROOT / '.env')
    load_dotenv(ROOT / 'configs' / '.env')
    service = yt_service()
    exclude_ids = load_exclude_ids(args.exclude_ids)
    queries = [args.query] if args.query else DEFAULT_QUERIES
    ingested_at = datetime.now(timezone.utc).isoformat()

    video_ids_by_query: dict[str, list[str]] = {}
    all_candidate_video_ids: list[str] = []
    for query in queries:
        unique_ids: list[str] = []
        seen_video_ids: set[str] = set()
        for strategy in search_strategies:
            video_ids = search_videos(
                service,
                query=query,
                max_results=args.videos_per_query,
                relevance_language=args.lang,
                published_after=strategy['published_after'],
                published_before=strategy['published_before'],
                order=strategy['order'],
            )
            for video_id in video_ids:
                if video_id in seen_video_ids:
                    continue
                unique_ids.append(video_id)
                seen_video_ids.add(video_id)
        video_ids_by_query[query] = unique_ids
        all_candidate_video_ids.extend(unique_ids)

    rows: list[dict[str, Any]] = []
    seen_comment_ids: set[str] = set()

    for query, video_ids in video_ids_by_query.items():
        for video_id in video_ids:
            batch = fetch_comments_for_video_extended(
                service,
                video_id=video_id,
                per_video_cap=args.per_video_cap,
                sleep_s=args.sleep,
            )
            for raw in batch:
                comment_id = str(raw.get('comment_id', '')).strip()
                if not comment_id or comment_id in seen_comment_ids or comment_id in exclude_ids:
                    continue
                if not in_time_window(raw.get('published_at'), window['comment_after'], window['comment_before']):
                    continue

                row = build_output_row(raw, topic=args.topic, query=query, ingested_at=ingested_at)
                if not row['text']:
                    continue

                rows.append(row)
                seen_comment_ids.add(comment_id)
                if len(rows) >= args.max_comments:
                    break
            if len(rows) >= args.max_comments:
                break
        if len(rows) >= args.max_comments:
            break

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    unique_candidate_videos = len(list(dict.fromkeys(all_candidate_video_ids)))
    strategy_names = ','.join(str(strategy['name']) for strategy in search_strategies)
    print(
        f"Saved {len(rows)} comments to {output_path} | "
        f"label={window['label']} | "
        f"comment_window=[{window['comment_after']} .. {window['comment_before']}] | "
        f"days={window['day_count']} | queries={len(queries)} | candidate_videos={unique_candidate_videos} | "
        f"search_strategies={strategy_names}"
    )

    if len(rows) < min(25, args.max_comments):
        print(
            '[WARN] Low comment volume for the selected window. '
            'Consider increasing --videos-per-query, widening --days-back, or using a more specific topical --query if you expect a larger daily sample.'
        )


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as exc:
        print(f'[ERROR] {exc}')
        raise SystemExit(2)



