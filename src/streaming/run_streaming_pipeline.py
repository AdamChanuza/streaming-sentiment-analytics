import argparse
import os
import subprocess
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
ROOT = CURRENT_DIR.parents[1]
UTILS_DIR = ROOT / 'src' / 'utils'
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from prediction_contracts import build_default_run_id
from spark_runtime import resolve_spark_master


AMANDA_SENTIMENT = CURRENT_DIR / 'spark_streaming_amanda.py'
AMANDA_AGGREGATIONS = CURRENT_DIR / 'spark_streaming_aggregations_amanda.py'
DL_SENTIMENT = CURRENT_DIR / 'spark_streaming_dl.py'
DL_AGGREGATIONS = CURRENT_DIR / 'spark_streaming_aggregations_dl.py'

DEFAULT_INPUT_DIR = str(ROOT / 'outputs' / 'runtime' / 'input')
DEFAULT_OUTPUT_ROOT = str(ROOT / 'outputs' / 'runtime' / 'streaming')
DEFAULT_CHECKPOINT_ROOT = str(ROOT / 'outputs' / 'runtime' / 'checkpoints')
DEFAULT_TRIGGER = '5 seconds'
DEFAULT_AGG_TRIGGER = '10 seconds'
DEFAULT_METRICS_PATH = str(ROOT / 'outputs' / 'runtime' / 'streaming' / '_metrics' / 'streaming_runtime_metrics.csv')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Official streaming entrypoint with AmandaML and MorganaDL modes.'
    )
    parser.add_argument(
        '--model', '--mode',
        dest='model',
        choices=['amanda', 'dl', 'both'],
        default='amanda',
        help="Which streaming classifier path to start. Use 'both' to run AmandaML and MorganaDL together.",
    )
    parser.add_argument(
        '--skip-aggregations',
        action='store_true',
        help='Start only the sentiment scoring stream for the selected model(s).',
    )
    parser.add_argument('--available-now', action='store_true', help='Drain scoring and aggregation in sequence and exit.')
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR, help='Input directory watched by file-based streaming.')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_ROOT, help='Root output directory for streaming artifacts.')
    parser.add_argument('--checkpoint-dir', default=DEFAULT_CHECKPOINT_ROOT, help='Root checkpoint directory for streaming.')
    parser.add_argument('--metrics-path', default=DEFAULT_METRICS_PATH, help='Combined CSV for runtime metrics.')
    parser.add_argument('--trigger', '--trigger-interval', dest='trigger_interval', default=DEFAULT_TRIGGER, help='Scoring trigger interval.')
    parser.add_argument('--aggregations-trigger', '--aggregations-trigger-interval', dest='aggregations_trigger_interval', default=DEFAULT_AGG_TRIGGER, help='Aggregation trigger interval.')
    parser.add_argument('--max-files-per-trigger', type=int, default=1, help='Scoring maxFilesPerTrigger.')
    parser.add_argument('--aggregations-max-files-per-trigger', type=int, default=20, help='Aggregation maxFilesPerTrigger.')
    parser.add_argument('--num-partitions', type=int, default=None, help='Optional explicit micro-batch repartition.')
    parser.add_argument('--run-id', default=None, help='Optional run identifier shared across all child processes.')
    parser.add_argument('--master', default=None, help='Spark master. Falls back to SPARK_MASTER or local[*].')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='Optional MorganaDL device override.')
    parser.add_argument('--model-dir', default=None, help='Optional MorganaDL model directory override.')
    parser.add_argument('--text-col', default='text', help='Preferred MorganaDL text column.')
    parser.add_argument('--batch-size', type=int, default=16, help='MorganaDL transformer batch size.')
    parser.add_argument('--max-length', type=int, default=256, help='MorganaDL tokenizer max length.')
    parser.add_argument(
        '--dl-inference-mode',
        choices=['partitioned', 'driver_safe'],
        default='driver_safe',
        help='MorganaDL streaming mode. driver_safe keeps transformer inference on the driver for local Windows stability; partitioned keeps the experimental Spark worker path.',
    )

    parser.add_argument('--predictions-output-dir', help='Legacy single-model override for predictions parquet.')
    parser.add_argument('--predictions-checkpoint-dir', help='Legacy single-model override for predictions checkpoint.')
    parser.add_argument('--aggregations-output-dir', help='Legacy single-model override for daily parquet.')
    parser.add_argument('--aggregations-csv-dir', help='Legacy single-model override for daily CSV.')
    parser.add_argument('--aggregations-checkpoint-dir', help='Legacy single-model override for daily checkpoint.')
    return parser.parse_args()


def ensure_supported_overrides(args) -> None:
    legacy_overrides = [
        args.predictions_output_dir,
        args.predictions_checkpoint_dir,
        args.aggregations_output_dir,
        args.aggregations_csv_dir,
        args.aggregations_checkpoint_dir,
    ]
    if args.model == 'both' and any(value for value in legacy_overrides):
        raise ValueError('Legacy single-model output overrides are not supported with --model both. Use --output-dir and --checkpoint-dir.')


def resolve_model_paths(args, model_key: str) -> dict[str, str]:
    output_root = Path(args.output_dir)
    checkpoint_root = Path(args.checkpoint_dir)

    if args.model == model_key and args.predictions_output_dir:
        predictions_output = Path(args.predictions_output_dir)
    else:
        predictions_output = output_root / model_key / 'predictions'

    if args.model == model_key and args.predictions_checkpoint_dir:
        predictions_checkpoint = Path(args.predictions_checkpoint_dir)
    else:
        predictions_checkpoint = checkpoint_root / model_key / 'predictions'

    if args.model == model_key and args.aggregations_output_dir:
        aggregations_output = Path(args.aggregations_output_dir)
    else:
        aggregations_output = output_root / model_key / 'daily'

    if args.model == model_key and args.aggregations_csv_dir:
        aggregations_csv = Path(args.aggregations_csv_dir)
    else:
        aggregations_csv = output_root / model_key / 'daily_csv'

    if args.model == model_key and args.aggregations_checkpoint_dir:
        aggregations_checkpoint = Path(args.aggregations_checkpoint_dir)
    else:
        aggregations_checkpoint = checkpoint_root / model_key / 'daily'

    return {
        'predictions_output': str(predictions_output),
        'predictions_checkpoint': str(predictions_checkpoint),
        'aggregations_output': str(aggregations_output),
        'aggregations_csv': str(aggregations_csv),
        'aggregations_checkpoint': str(aggregations_checkpoint),
    }


def build_sentiment_args(args, model_key: str, run_id: str, spark_master: str) -> list[str]:
    paths = resolve_model_paths(args, model_key)
    sentiment_args = [
        '--input-dir', args.input_dir,
        '--output-dir', paths['predictions_output'],
        '--checkpoint-dir', paths['predictions_checkpoint'],
        '--metrics-path', args.metrics_path,
        '--trigger-interval', args.trigger_interval,
        '--max-files-per-trigger', str(args.max_files_per_trigger),
        '--run-id', run_id,
        '--master', spark_master,
    ]
    if args.available_now:
        sentiment_args.append('--available-now')
    if args.num_partitions is not None:
        sentiment_args += ['--num-partitions', str(args.num_partitions)]
    if model_key == 'dl':
        sentiment_args += [
            '--device', args.device,
            '--text-col', args.text_col,
            '--batch-size', str(args.batch_size),
            '--max-length', str(args.max_length),
            '--dl-inference-mode', args.dl_inference_mode,
        ]
        if args.model_dir:
            sentiment_args += ['--model-dir', args.model_dir]
    return sentiment_args


def build_aggregation_args(args, model_key: str, run_id: str, spark_master: str) -> list[str]:
    paths = resolve_model_paths(args, model_key)
    command = [
        '--input-dir', paths['predictions_output'],
        '--output-parquet', paths['aggregations_output'],
        '--output-csv', paths['aggregations_csv'],
        '--checkpoint-dir', paths['aggregations_checkpoint'],
        '--trigger-interval', args.aggregations_trigger_interval,
        '--max-files-per-trigger', str(args.aggregations_max_files_per_trigger),
        '--master', spark_master,
        '--run-id-filter', run_id,
    ]
    if args.available_now:
        command.append('--available-now')
    return command


def start_process(script_path: Path, extra_args: list[str] | None = None) -> subprocess.Popen:
    cmd = [sys.executable, str(script_path)] + (extra_args or [])
    env = os.environ.copy()
    env.setdefault('PYTHONUNBUFFERED', '1')
    return subprocess.Popen(cmd, cwd=str(ROOT), env=env)


def selected_models(model: str) -> list[str]:
    if model == 'both':
        return ['amanda', 'dl']
    return [model]


def main():
    args = parse_args()
    ensure_supported_overrides(args)

    spark_master = resolve_spark_master(args.master)
    models = selected_models(args.model)
    run_id = args.run_id or build_default_run_id('streaming', args.model)

    scripts = {
        'amanda': {
            'sentiment': AMANDA_SENTIMENT,
            'aggregations': AMANDA_AGGREGATIONS,
            'description': 'AmandaML final ML model with partitioned Spark inference',
        },
        'dl': {
            'sentiment': DL_SENTIMENT,
            'aggregations': DL_AGGREGATIONS,
            'description': 'MorganaDL transformer with driver_safe local mode and experimental partitioned mode',
        },
    }

    print('[INFO] Active system layer: Apache Spark Structured Streaming')
    print(f'[INFO] Selected streaming model(s): {", ".join(models)}')
    print(f'[INFO] Shared run_id: {run_id}')
    print(f'[INFO] Spark master: {spark_master}')
    print(f'[INFO] Input dir: {args.input_dir}')
    print(f'[INFO] Output root: {args.output_dir}')
    print(f'[INFO] Checkpoint root: {args.checkpoint_dir}')
    if 'dl' in models:
        print(f'[INFO] MorganaDL inference mode: {args.dl_inference_mode}')

    if args.available_now and not args.run_id:
        raise SystemExit('--available-now requires a stable --run-id. Reuse it with the same checkpoints.')

    processes = []
    for model_key in models:
        selected = scripts[model_key]
        sentiment_args = build_sentiment_args(args, model_key, run_id, spark_master)
        aggregation_args = build_aggregation_args(args, model_key, run_id, spark_master)

        print(f"[INFO] Starting {model_key} sentiment stream: {selected['description']}")
        scoring = start_process(selected['sentiment'], sentiment_args)
        if args.available_now:
            if code := scoring.wait():
                raise SystemExit(code)
        else:
            processes.append(scoring)

        if not args.skip_aggregations:
            print(f'[INFO] Starting {model_key} daily aggregation stream.')
            aggregation = start_process(selected['aggregations'], aggregation_args)
            if args.available_now:
                if code := aggregation.wait():
                    raise SystemExit(code)
            else:
                processes.append(aggregation)

    try:
        exit_codes = [proc.wait() for proc in processes]
    except KeyboardInterrupt:
        print('\n[INFO] KeyboardInterrupt received. Terminating streaming processes...')
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        return

    if any(code != 0 for code in exit_codes):
        raise SystemExit(max(code for code in exit_codes if code != 0))


if __name__ == '__main__':
    main()