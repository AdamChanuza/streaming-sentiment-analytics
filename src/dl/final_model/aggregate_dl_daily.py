import argparse
import os
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
UTILS_DIR = ROOT / 'src' / 'utils'
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from prediction_contracts import build_daily_aggregation_frame


DEFAULT_INPUT_PATH = str(ROOT / 'outputs' / 'reports' / 'dl_predictions_iphone17.csv')
DEFAULT_OUTPUT_CSV = str(ROOT / 'outputs' / 'aggregations' / 'dl_daily_sentiment.csv')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Aggregate MorganaDL predictions into daily sentiment counts.'
    )
    parser.add_argument('--input', default=DEFAULT_INPUT_PATH, help='Input predictions CSV path.')
    parser.add_argument('--output', default=DEFAULT_OUTPUT_CSV, help='Output daily aggregation CSV path.')
    return parser.parse_args()


def main(input_path: str = DEFAULT_INPUT_PATH, output_csv: str = DEFAULT_OUTPUT_CSV):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f'Missing: {input_path}')

    df = pd.read_csv(input_path)
    if df.empty:
        raise ValueError('Input predictions file is empty.')

    daily = build_daily_aggregation_frame(df, model_key='dl', processing_mode='batch')

    output_dir = os.path.dirname(output_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    daily.to_csv(output_csv, index=False, encoding='utf-8')

    print('[OK] MorganaDL daily aggregation saved.')
    print(f'[INFO] Output: {output_csv}')
    print(f'[INFO] Days: {len(daily)}')
    if not daily.empty:
        print(f"[INFO] Date range: {daily['event_date'].min()} -> {daily['event_date'].max()}")
    return daily


if __name__ == '__main__':
    args = parse_args()
    main(input_path=args.input, output_csv=args.output)
