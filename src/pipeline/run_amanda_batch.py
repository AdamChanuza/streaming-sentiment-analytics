import argparse
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
AMANDA_DIR = SRC_ROOT / 'ml' / 'amanda'
for extra in [CURRENT_DIR, AMANDA_DIR]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from aggregate_amanda_daily import main as aggregate_daily_main
from predict_amanda_exp20 import main as predict_main


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = str(ROOT / 'examples' / 'comments.jsonl')
DEFAULT_PREDICTIONS_OUTPUT = str(ROOT / 'outputs' / 'runtime' / 'batch' / 'amanda_predictions_iphone17.csv')
DEFAULT_DAILY_OUTPUT = str(ROOT / 'outputs' / 'runtime' / 'batch' / 'amanda_daily_sentiment.csv')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Batch entrypoint for AmandaML (legacy Amanda / EXP20) final ML flow.'
    )
    parser.add_argument('--input', default=DEFAULT_INPUT_PATH, help='Input comments file (.jsonl or .csv).')
    parser.add_argument(
        '--predictions-output',
        default=DEFAULT_PREDICTIONS_OUTPUT,
        help='Path for row-level AmandaML predictions.',
    )
    parser.add_argument(
        '--daily-output',
        default=DEFAULT_DAILY_OUTPUT,
        help='Path for daily AmandaML aggregation.',
    )
    parser.add_argument('--run-id', default=None, help='Optional run identifier stored in prediction outputs.')
    parser.add_argument(
        '--skip-aggregate',
        action='store_true',
        help='Only run row-level inference and skip daily aggregation.',
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print('[INFO] Step 1/2: AmandaML inference')
    predict_main(
        input_path=args.input,
        output_path=args.predictions_output,
        run_id=args.run_id,
        processing_mode='batch',
        batch_id=0,
    )

    if args.skip_aggregate:
        print('[INFO] Aggregation skipped by flag --skip-aggregate.')
        return

    print('[INFO] Step 2/2: AmandaML daily aggregation')
    aggregate_daily_main(
        input_path=args.predictions_output,
        output_csv=args.daily_output,
    )

    print('[OK] AmandaML batch flow finished.')
    print(f'[INFO] Predictions: {args.predictions_output}')
    print(f'[INFO] Daily aggregate: {args.daily_output}')


if __name__ == '__main__':
    main()
