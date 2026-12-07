import argparse
import csv
import json
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
UTILS_DIR = SRC_ROOT / 'utils'
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from prediction_contracts import iso_utc_now
from spark_runtime import apply_optional_hadoop_library_path, configure_spark_environment, resolve_spark_master


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT_DIR = ROOT / 'outputs' / 'validation'


def parse_args():
    parser = argparse.ArgumentParser(description='Validate 1:1 completeness between input rows and prediction rows.')
    parser.add_argument('--input-file', required=True, help='Source CSV/JSONL/JSON input file.')
    parser.add_argument('--predictions-path', required=True, help='Predictions CSV/JSONL file or parquet directory.')
    parser.add_argument('--model-name', required=True, help='Logical model name used in the report.')
    parser.add_argument('--mode', required=True, choices=['batch', 'streaming'], help='Processing mode used in the report.')
    parser.add_argument('--report-path', default=None, help='Optional report path (.json or .csv).')
    parser.add_argument('--master', default=None, help='Spark master for parquet counting when needed.')
    return parser.parse_args()


def count_input_rows(path: str) -> int:
    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f'Missing input file: {path}')

    suffix = input_path.suffix.lower()
    if suffix == '.csv':
        with open(input_path, 'r', encoding='utf-8-sig', newline='') as handle:
            reader = csv.reader(handle)
            next(reader, None)
            return sum(1 for _ in reader)

    if suffix in ['.json', '.jsonl']:
        with open(input_path, 'r', encoding='utf-8-sig') as handle:
            return sum(1 for line in handle if line.strip())

    raise ValueError(f'Unsupported input format: {suffix}')


def count_prediction_rows(path: str, master: str | None = None) -> int:
    prediction_path = Path(path)
    if not prediction_path.exists():
        raise FileNotFoundError(f'Missing predictions path: {path}')

    if prediction_path.is_dir() or prediction_path.suffix.lower() == '.parquet':
        return count_parquet_rows(str(prediction_path), master=master)

    return count_input_rows(str(prediction_path))


def count_parquet_rows(path: str, master: str | None = None) -> int:
    from pyspark.sql import SparkSession

    spark_env = configure_spark_environment(extra_python_paths=[SRC_ROOT, UTILS_DIR])
    spark_master = resolve_spark_master(master)
    builder = SparkSession.builder.appName('PredictionCompletenessValidation').master(spark_master)
    builder = apply_optional_hadoop_library_path(builder, spark_env)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel('ERROR')
    try:
        return spark.read.parquet(path).count()
    finally:
        spark.stop()


def build_report(args, input_rows: int, output_rows: int) -> dict:
    return {
        'checked_at': iso_utc_now(),
        'model_name': args.model_name,
        'mode': args.mode,
        'input_file': args.input_file,
        'predictions_path': args.predictions_path,
        'input_rows': int(input_rows),
        'prediction_rows': int(output_rows),
        'is_complete': bool(input_rows == output_rows),
    }


def save_report(report: dict, report_path: str | None) -> str:
    target_path = Path(report_path) if report_path else DEFAULT_REPORT_DIR / f"{report['model_name']}_{report['mode']}_completeness.json"
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if target_path.suffix.lower() == '.csv':
        with open(target_path, 'w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report.keys()))
            writer.writeheader()
            writer.writerow(report)
    else:
        with open(target_path, 'w', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)

    return str(target_path)


def main():
    args = parse_args()
    input_rows = count_input_rows(args.input_file)
    output_rows = count_prediction_rows(args.predictions_path, master=args.master)
    report = build_report(args, input_rows=input_rows, output_rows=output_rows)
    saved_report_path = save_report(report, args.report_path)

    print(f"[INFO] Input rows: {input_rows}")
    print(f"[INFO] Prediction rows: {output_rows}")
    print(f"[INFO] Report: {saved_report_path}")

    if input_rows != output_rows:
        print('[ERROR] Completeness validation failed: input and output row counts do not match.')
        raise SystemExit(1)

    print('[OK] Completeness validation passed.')


if __name__ == '__main__':
    main()
