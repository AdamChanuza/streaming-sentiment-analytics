import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
VALIDATION_DIR = SRC_ROOT / 'validation'
UTILS_DIR = SRC_ROOT / 'utils'
for extra in [CURRENT_DIR, SRC_ROOT, VALIDATION_DIR, UTILS_DIR]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from prediction_contracts import iso_utc_now
from simulate_stream_input import read_input_records, simulate_stream_input
from validate_prediction_completeness import count_prediction_rows


ROOT = Path(__file__).resolve().parents[2]
RUN_STREAMING_PIPELINE = ROOT / 'src' / 'streaming' / 'run_streaming_pipeline.py'
DEFAULT_INPUT_FILE = str(ROOT / 'examples' / 'comments.jsonl')
DEFAULT_OUTPUT_CSV = str(ROOT / 'outputs' / 'benchmarks' / 'streaming_benchmark.csv')
DEFAULT_WORK_ROOT = str(ROOT / 'outputs' / 'benchmarks' / 'streaming_benchmark_runs')
DEFAULT_SIZES = '1000,3000,5000,10000'


BENCHMARK_COLUMNS = [
    'checked_at',
    'model',
    'dataset_size',
    'run_id',
    'input_rows',
    'output_rows',
    'completeness_ok',
    'total_batches',
    'total_prediction_time_sec',
    'total_write_time_sec',
    'total_batch_time_sec',
    'effective_records_per_second',
    'trigger_interval',
    'num_partitions',
    'predictions_path',
    'metrics_path',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Run a local streaming benchmark for AmandaML or MorganaDL.')
    parser.add_argument('--model', choices=['amanda', 'dl'], required=True, help='Which streaming model to benchmark.')
    parser.add_argument('--input-file', default=DEFAULT_INPUT_FILE, help='Source input file used to create benchmark subsets.')
    parser.add_argument('--sizes', default=DEFAULT_SIZES, help='Comma-separated list of record counts, e.g. 1000,3000,5000.')
    parser.add_argument('--chunk-size', type=int, default=200, help='How many rows the simulator emits per file.')
    parser.add_argument('--sleep-sec', type=float, default=0.0, help='Delay between emitted chunks.')
    parser.add_argument('--startup-wait-sec', type=float, default=5.0, help='Wait time after starting streaming before feeding files.')
    parser.add_argument('--timeout-sec', type=float, default=180.0, help='How long to wait for predictions to appear.')
    parser.add_argument('--trigger-interval', default='5 seconds', help='Scoring trigger interval passed to streaming.')
    parser.add_argument('--num-partitions', type=int, default=None, help='Optional explicit repartition for each run.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='DL device override.')
    parser.add_argument('--batch-size', type=int, default=16, help='DL transformer batch size.')
    parser.add_argument('--max-length', type=int, default=256, help='DL tokenizer max length.')
    parser.add_argument('--master', default=None, help='Spark master passed to streaming and validation.')
    parser.add_argument('--output-csv', default=DEFAULT_OUTPUT_CSV, help='CSV file with benchmark results.')
    parser.add_argument('--work-root', default=DEFAULT_WORK_ROOT, help='Root directory for temporary benchmark runs.')
    return parser.parse_args()


def parse_sizes(value: str) -> list[int]:
    sizes = []
    for chunk in value.split(','):
        cleaned = chunk.strip()
        if not cleaned:
            continue
        sizes.append(int(cleaned))
    if not sizes:
        raise ValueError('At least one benchmark size must be provided.')
    return sizes


def write_subset_file(input_file: str, target_path: Path, size: int) -> int:
    records = read_input_records(input_file, max_records=size)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, 'w', encoding='utf-8') as handle:
        for row in records:
            import json
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    return len(records)


def append_benchmark_row(output_csv: str, row: dict) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists()
    with open(output_path, 'a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({column: row.get(column) for column in BENCHMARK_COLUMNS})


def load_metrics(metrics_path: Path, run_id: str, model_name: str) -> list[dict]:
    if not metrics_path.exists():
        return []
    with open(metrics_path, 'r', encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row.get('run_id') == run_id and row.get('model_name') == model_name]


def wait_for_predictions(predictions_path: Path, expected_rows: int, timeout_sec: float, master: str | None) -> int:
    deadline = time.time() + timeout_sec
    last_count = 0
    while time.time() < deadline:
        if predictions_path.exists():
            try:
                last_count = count_prediction_rows(str(predictions_path), master=master)
            except Exception:
                last_count = 0
            if last_count >= expected_rows:
                return last_count
        time.sleep(2.0)
    return last_count


def build_stream_command(args, input_dir: Path, output_dir: Path, checkpoint_dir: Path, run_id: str) -> list[str]:
    command = [
        sys.executable,
        str(RUN_STREAMING_PIPELINE),
        '--model', args.model,
        '--input-dir', str(input_dir),
        '--output-dir', str(output_dir),
        '--checkpoint-dir', str(checkpoint_dir),
        '--trigger-interval', args.trigger_interval,
        '--max-files-per-trigger', '1',
        '--run-id', run_id,
        '--skip-aggregations',
        '--device', args.device,
        '--batch-size', str(args.batch_size),
        '--max-length', str(args.max_length),
    ]
    if args.num_partitions is not None:
        command += ['--num-partitions', str(args.num_partitions)]
    if args.master:
        command += ['--master', args.master]
    return command


def benchmark_single_size(args, size: int) -> dict:
    run_id = f'benchmark-{args.model}-{size}-{int(time.time())}'
    work_root = Path(args.work_root) / run_id
    input_stream_dir = work_root / 'input'
    output_root = work_root / 'output'
    checkpoint_root = work_root / 'checkpoints'
    subset_file = work_root / f'input_{size}.jsonl'
    metrics_path = output_root / '_metrics' / 'streaming_runtime_metrics.csv'
    predictions_path = output_root / args.model / 'predictions'
    model_name = 'AmandaML' if args.model == 'amanda' else 'MorganaDL'

    input_rows = write_subset_file(args.input_file, subset_file, size=size)
    input_stream_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    process = subprocess.Popen(
        build_stream_command(args, input_stream_dir, output_root, checkpoint_root, run_id),
        cwd=str(ROOT),
    )

    try:
        time.sleep(args.startup_wait_sec)
        simulate_stream_input(
            input_file=str(subset_file),
            output_dir=str(input_stream_dir),
            chunk_size=args.chunk_size,
            sleep_sec=args.sleep_sec,
            max_records=input_rows,
        )
        output_rows = wait_for_predictions(
            predictions_path=predictions_path,
            expected_rows=input_rows,
            timeout_sec=args.timeout_sec,
            master=args.master,
        )
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()

    metrics_rows = load_metrics(metrics_path=metrics_path, run_id=run_id, model_name=model_name)
    total_prediction_time = sum(float(row.get('prediction_time_sec') or 0.0) for row in metrics_rows)
    total_write_time = sum(float(row.get('write_time_sec') or 0.0) for row in metrics_rows)
    total_batch_time = sum(float(row.get('total_batch_time_sec') or 0.0) for row in metrics_rows)
    effective_rps = round(output_rows / total_batch_time, 4) if total_batch_time > 0 else None

    return {
        'checked_at': iso_utc_now(),
        'model': args.model,
        'dataset_size': int(size),
        'run_id': run_id,
        'input_rows': int(input_rows),
        'output_rows': int(output_rows),
        'completeness_ok': bool(input_rows == output_rows),
        'total_batches': len(metrics_rows),
        'total_prediction_time_sec': round(total_prediction_time, 4),
        'total_write_time_sec': round(total_write_time, 4),
        'total_batch_time_sec': round(total_batch_time, 4),
        'effective_records_per_second': effective_rps,
        'trigger_interval': args.trigger_interval,
        'num_partitions': args.num_partitions,
        'predictions_path': str(predictions_path),
        'metrics_path': str(metrics_path),
    }


def main():
    args = parse_args()
    sizes = parse_sizes(args.sizes)

    for size in sizes:
        print(f'[INFO] Running benchmark for model={args.model}, size={size}')
        row = benchmark_single_size(args, size)
        append_benchmark_row(args.output_csv, row)
        print(f"[INFO] Benchmark row saved: completeness_ok={row['completeness_ok']}, total_batch_time_sec={row['total_batch_time_sec']}")

    print(f'[OK] Benchmark results saved to {args.output_csv}')


if __name__ == '__main__':
    main()
