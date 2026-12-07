from __future__ import annotations

import argparse
import html
import math
from datetime import datetime
from pathlib import Path

import pandas as pd


SENTIMENT_ORDER = ['negative', 'neutral', 'positive']
SENTIMENT_COLORS = {
    'negative': '#d9534f',
    'neutral': '#f0ad4e',
    'positive': '#5cb85c',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate a local HTML sentiment report for AmandaML and MorganaDL in daily operational mode.'
    )
    parser.add_argument('--date', help='Single date in YYYY-MM-DD format.')
    parser.add_argument('--start-date', help='Range start date in YYYY-MM-DD format.')
    parser.add_argument('--end-date', help='Range end date in YYYY-MM-DD format.')
    parser.add_argument('--input', required=True, help='Input JSONL used for the daily run.')
    parser.add_argument('--amanda-agg', required=True, help='AmandaML daily aggregation CSV.')
    parser.add_argument('--dl-agg', required=True, help='MorganaDL daily aggregation CSV.')
    parser.add_argument('--output', required=True, help='HTML output path.')
    args = parser.parse_args()

    if args.date and (args.start_date or args.end_date):
        parser.error('Use either --date or --start-date/--end-date, not both.')
    if not args.date and not (args.start_date and args.end_date):
        parser.error('Provide --date or both --start-date and --end-date.')
    if (args.start_date and not args.end_date) or (args.end_date and not args.start_date):
        parser.error('Provide both --start-date and --end-date for range mode.')

    return args


def resolve_label(args: argparse.Namespace) -> dict[str, str | int]:
    if args.date:
        return {
            'label': args.date,
            'title_suffix': args.date,
            'start_date': args.date,
            'end_date': args.date,
            'day_count': 1,
        }

    start_dt = datetime.strptime(args.start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(args.end_date, '%Y-%m-%d')
    if start_dt > end_dt:
        raise ValueError('--start-date must be earlier than or equal to --end-date.')

    return {
        'label': f"{args.start_date}_to_{args.end_date}",
        'title_suffix': f"{args.start_date} to {args.end_date}",
        'start_date': args.start_date,
        'end_date': args.end_date,
        'day_count': (end_dt - start_dt).days + 1,
    }


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('r', encoding='utf-8-sig') as handle:
        return sum(1 for line in handle if line.strip())


def load_aggregation(path: Path, start_date: str, end_date: str) -> dict[str, float]:
    df = pd.read_csv(path)
    if df.empty:
        return {'n_comments': 0, **{label: 0 for label in SENTIMENT_ORDER}}

    if 'event_date' in df.columns:
        df['event_date'] = df['event_date'].astype(str)
        df = df[(df['event_date'] >= start_date) & (df['event_date'] <= end_date)]

    if df.empty:
        return {'n_comments': 0, **{label: 0 for label in SENTIMENT_ORDER}}

    return {
        'n_comments': int(df['n_comments'].sum()) if 'n_comments' in df.columns else int(df[SENTIMENT_ORDER].sum().sum()),
        **{label: int(df[label].sum()) for label in SENTIMENT_ORDER},
    }


def with_percentages(summary: dict[str, float]) -> dict[str, float]:
    total = int(summary.get('n_comments', 0))
    result = dict(summary)
    for label in SENTIMENT_ORDER:
        count = int(summary.get(label, 0))
        result[f'pct_{label}'] = (count / total * 100.0) if total else 0.0
    return result


def polar_to_cartesian(cx: float, cy: float, radius: float, angle_deg: float) -> tuple[float, float]:
    angle_rad = math.radians(angle_deg - 90.0)
    return cx + radius * math.cos(angle_rad), cy + radius * math.sin(angle_rad)


def build_pie_chart_svg(summary: dict[str, float], chart_id: str) -> str:
    total = int(summary.get('n_comments', 0))
    if total <= 0:
        return (
            '<svg viewBox="0 0 240 240" class="pie" role="img" aria-label="No data">'
            '<circle cx="120" cy="120" r="90" fill="#f3f4f6" stroke="#d1d5db" stroke-width="2"></circle>'
            '<text x="120" y="120" text-anchor="middle" dominant-baseline="middle" fill="#6b7280" font-size="18">No data</text>'
            '</svg>'
        )

    start_angle = 0.0
    paths: list[str] = []
    cx = 120.0
    cy = 120.0
    radius = 90.0

    for label in SENTIMENT_ORDER:
        value = int(summary.get(label, 0))
        if value <= 0:
            continue
        sweep = 360.0 * value / total
        color = SENTIMENT_COLORS[label]

        if sweep >= 359.999:
            paths.append(
                f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{color}" stroke="#ffffff" stroke-width="1"></circle>'
            )
            continue

        end_angle = start_angle + sweep
        x1, y1 = polar_to_cartesian(cx, cy, radius, start_angle)
        x2, y2 = polar_to_cartesian(cx, cy, radius, end_angle)
        large_arc = 1 if sweep > 180.0 else 0
        path = (
            f'M {cx:.2f} {cy:.2f} '
            f'L {x1:.2f} {y1:.2f} '
            f'A {radius:.2f} {radius:.2f} 0 {large_arc} 1 {x2:.2f} {y2:.2f} Z'
        )
        paths.append(
            f'<path d="{path}" fill="{color}" stroke="#ffffff" stroke-width="1"></path>'
        )
        start_angle = end_angle

    paths_html = ''.join(paths)
    return f'<svg viewBox="0 0 240 240" class="pie" id="{chart_id}">{paths_html}</svg>'


def build_stats_list(summary: dict[str, float]) -> str:
    items = []
    for label in SENTIMENT_ORDER:
        items.append(
            '<li>'
            f'<span class="swatch" style="background:{SENTIMENT_COLORS[label]}"></span>'
            f'{html.escape(label.title())}: {int(summary[label])} '
            f'({summary[f"pct_{label}"]:.1f}%)'
            '</li>'
        )
    return '<ul class="stats">' + ''.join(items) + '</ul>'


def build_comparison_table(amanda: dict[str, float], dl: dict[str, float]) -> str:
    rows = []
    for model_name, summary in [('AmandaML - Machine Learning', amanda), ('MorganaDL - Deep Learning', dl)]:
        rows.append(
            '<tr>'
            f'<td>{html.escape(model_name)}</td>'
            f'<td>{int(summary["n_comments"])}</td>'
            f'<td>{int(summary["negative"])} ({summary["pct_negative"]:.1f}%)</td>'
            f'<td>{int(summary["neutral"])} ({summary["pct_neutral"]:.1f}%)</td>'
            f'<td>{int(summary["positive"])} ({summary["pct_positive"]:.1f}%)</td>'
            '</tr>'
        )
    return (
        '<table class="comparison">'
        '<thead><tr><th>Model</th><th>Comments</th><th>Negative</th><th>Neutral</th><th>Positive</th></tr></thead>'
        '<tbody>' + ''.join(rows) + '</tbody>'
        '</table>'
    )


def build_html(label: dict[str, str | int], input_count: int, amanda: dict[str, float], dl: dict[str, float]) -> str:
    title = f"Daily Sentiment Report - {label['title_suffix']}"
    subtitle = (
        f"Analysed range: {label['start_date']} to {label['end_date']} "
        f"({label['day_count']} day(s))"
    )
    return f"""<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #1f2937; background: #f8fafc; }}
    h1, h2 {{ margin-bottom: 8px; }}
    .meta {{ margin-bottom: 24px; color: #4b5563; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 24px; margin-bottom: 28px; }}
    .card {{ background: white; border: 1px solid #e5e7eb; border-radius: 14px; padding: 20px; box-shadow: 0 8px 24px rgba(15, 23, 42, 0.06); }}
    .pie {{ width: 240px; height: 240px; display: block; margin: 8px auto 16px; }}
    .stats {{ list-style: none; padding: 0; margin: 0; }}
    .stats li {{ margin: 8px 0; display: flex; align-items: center; gap: 10px; }}
    .swatch {{ display: inline-block; width: 14px; height: 14px; border-radius: 3px; }}
    .comparison {{ width: 100%; border-collapse: collapse; background: white; border-radius: 12px; overflow: hidden; }}
    .comparison th, .comparison td {{ border: 1px solid #e5e7eb; padding: 12px 14px; text-align: left; }}
    .comparison thead {{ background: #eef2ff; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class=\"meta\">
    <div>Report label: {html.escape(str(label['label']))}</div>
    <div>{html.escape(subtitle)}</div>
    <div>Input comments analysed: {input_count}</div>
  </div>

  <div class=\"grid\">
    <section class=\"card\">
      <h2>AmandaML</h2>
      <div>Model family: Machine Learning</div>
      <div>Total comments: {int(amanda['n_comments'])}</div>
      {build_pie_chart_svg(amanda, 'amanda-pie')}
      {build_stats_list(amanda)}
    </section>

    <section class=\"card\">
      <h2>MorganaDL</h2>
      <div>Model family: Deep Learning</div>
      <div>Total comments: {int(dl['n_comments'])}</div>
      {build_pie_chart_svg(dl, 'dl-pie')}
      {build_stats_list(dl)}
    </section>
  </div>

  <section class=\"card\">
    <h2>AmandaML vs MorganaDL comparison</h2>
    {build_comparison_table(amanda, dl)}
  </section>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    label = resolve_label(args)
    input_count = count_jsonl_rows(Path(args.input))
    amanda = with_percentages(load_aggregation(Path(args.amanda_agg), label['start_date'], label['end_date']))
    dl = with_percentages(load_aggregation(Path(args.dl_agg), label['start_date'], label['end_date']))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_html(label, input_count, amanda, dl), encoding='utf-8')
    print(f'HTML report saved to {output_path}')


if __name__ == '__main__':
    main()

