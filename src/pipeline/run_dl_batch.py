import argparse
import os
import sys
from pathlib import Path

import pandas as pd


CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
DL_DIR = SRC_ROOT / 'dl' / 'final_model'
UTILS_DIR = SRC_ROOT / 'utils'
for extra in [CURRENT_DIR, DL_DIR, UTILS_DIR]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from aggregate_dl_daily import main as aggregate_daily_main
from predict_dl_transformer import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_DIR,
    load_dl_artifacts,
    predict_dataframe,
)
from prediction_contracts import attach_unified_prediction_columns, build_default_run_id


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = str(ROOT / 'examples' / 'comments.jsonl')
DEFAULT_PREDICTIONS_OUTPUT = str(ROOT / 'outputs' / 'runtime' / 'batch' / 'dl_predictions_iphone17.csv')
DEFAULT_DAILY_OUTPUT = str(ROOT / 'outputs' / 'runtime' / 'batch' / 'dl_daily_sentiment.csv')
DEFAULT_BATCH_SIZE = 16
DEFAULT_INPUT_SEP = 'auto'


def normalize_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if 'published_at' not in out.columns:
        if 'created_utc' in out.columns:
            out['published_at'] = out['created_utc']
        elif 'publishedAt' in out.columns:
            out['published_at'] = out['publishedAt']
    else:
        if 'created_utc' in out.columns:
            out['published_at'] = out['published_at'].fillna(out['created_utc'])
        if 'publishedAt' in out.columns:
            out['published_at'] = out['published_at'].fillna(out['publishedAt'])

    return out


def parse_args():
    parser = argparse.ArgumentParser(description='Batch entrypoint for MorganaDL final DL flow.')
    parser.add_argument('--input', default=DEFAULT_INPUT_PATH, help='Input comments file (.jsonl or .csv).')
    parser.add_argument(
        '--predictions-output',
        default=DEFAULT_PREDICTIONS_OUTPUT,
        help='Path for row-level MorganaDL predictions.',
    )
    parser.add_argument(
        '--daily-output',
        default=DEFAULT_DAILY_OUTPUT,
        help='Path for daily MorganaDL aggregation.',
    )
    parser.add_argument('--model-dir', default=DEFAULT_MODEL_DIR, help='Directory with the MorganaDL model.')
    parser.add_argument('--input-sep', default=DEFAULT_INPUT_SEP, help="CSV separator or 'auto'.")
    parser.add_argument('--text-col', default='text_clean', help='Preferred text column for MorganaDL inference.')
    parser.add_argument('--id-col', default=None, help='Optional identifier column to preserve explicitly.')
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--max-length', type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--local-files-only', action='store_true', default=False)
    parser.add_argument('--run-id', default=None, help='Optional run identifier stored in prediction outputs.')
    parser.add_argument(
        '--skip-aggregate',
        action='store_true',
        help='Only run row-level inference and skip daily aggregation.',
    )
    return parser.parse_args()


def load_input(path: str, input_sep: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing input file: {path}')

    ext = Path(path).suffix.lower()
    if ext == '.csv':
        if input_sep == 'auto':
            df = pd.read_csv(path, sep=None, engine='python')
        else:
            df = pd.read_csv(path, sep=input_sep)
    elif ext in ['.jsonl', '.json']:
        with open(path, 'r', encoding='utf-8-sig') as handle:
            df = pd.read_json(handle, lines=True)
    else:
        raise ValueError(f'Unsupported input format: {ext}. Use .csv or .jsonl')

    if df.empty:
        raise ValueError('Input file loaded, but it contains 0 rows.')

    return normalize_time_columns(df)


def save_predictions(df: pd.DataFrame, output_path: str) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')


def main():
    args = parse_args()
    df = load_input(args.input, args.input_sep)
    print(f'[INFO] Input rows: {len(df)}')
    print(f'[INFO] Model dir: {args.model_dir}')
    print(f'[INFO] Device request: {args.device}')

    artifacts = load_dl_artifacts(
        model_dir=args.model_dir,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    preds = predict_dataframe(
        df=df,
        artifacts=artifacts,
        text_col=args.text_col,
        id_col=args.id_col,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    preds = attach_unified_prediction_columns(
        preds,
        model_key='dl',
        processing_mode='batch',
        batch_id=0,
        run_id=args.run_id or build_default_run_id('batch', 'dl'),
        source_file=args.input,
    )
    save_predictions(preds, args.predictions_output)

    print('[OK] MorganaDL batch inference finished.')
    print(f'[INFO] Predictions: {args.predictions_output}')
    print(f"[INFO] Device used: {preds['device_used'].iloc[0]}")
    print(f"[INFO] Pred distribution: {preds['dl_pred'].value_counts().to_dict()}")

    if args.skip_aggregate:
        print('[INFO] Aggregation skipped by flag --skip-aggregate.')
        return preds

    aggregate_daily_main(input_path=args.predictions_output, output_csv=args.daily_output)
    print('[OK] MorganaDL batch flow finished.')
    print(f'[INFO] Daily aggregate: {args.daily_output}')
    return preds


if __name__ == '__main__':
    main()
