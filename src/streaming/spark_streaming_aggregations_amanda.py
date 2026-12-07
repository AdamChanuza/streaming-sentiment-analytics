import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from spark_streaming_aggregations_common import build_parser, run_streaming_aggregation


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = str(ROOT / 'outputs' / 'runtime' / 'streaming' / 'amanda' / 'predictions')
DEFAULT_OUTPUT_PARQUET = str(ROOT / 'outputs' / 'runtime' / 'streaming' / 'amanda' / 'daily')
DEFAULT_OUTPUT_CSV = str(ROOT / 'outputs' / 'runtime' / 'streaming' / 'amanda' / 'daily_csv')
DEFAULT_CHECKPOINT_DIR = str(ROOT / 'outputs' / 'runtime' / 'checkpoints' / 'amanda' / 'daily')


def parse_args():
    parser = build_parser(
        description='Aggregate AmandaML stream predictions into daily outputs using the shared schema.',
        default_input_dir=DEFAULT_INPUT_DIR,
        default_output_parquet=DEFAULT_OUTPUT_PARQUET,
        default_output_csv=DEFAULT_OUTPUT_CSV,
        default_checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
    )
    return parser.parse_args()


def main():
    run_streaming_aggregation(parse_args(), log_label='AmandaML')


if __name__ == '__main__':
    main()
