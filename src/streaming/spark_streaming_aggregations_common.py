import argparse
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col


CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
UTILS_DIR = SRC_ROOT / 'utils'
for extra in [CURRENT_DIR, SRC_ROOT, UTILS_DIR]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from spark_runtime import apply_optional_hadoop_library_path, configure_spark_environment, resolve_spark_master
from streaming_contracts import DAILY_AGGREGATION_SCHEMA, PREDICTION_OUTPUT_SCHEMA, build_daily_aggregation
from prediction_contracts import iso_utc_now


DEFAULT_TRIGGER = '10 seconds'


def build_parser(
    description: str,
    default_input_dir: str,
    default_output_parquet: str,
    default_output_csv: str,
    default_checkpoint_dir: str,
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input-dir', default=default_input_dir, help='Predictions parquet directory.')
    parser.add_argument('--output-parquet', default=default_output_parquet, help='Daily aggregation parquet directory.')
    parser.add_argument('--output-csv', default=default_output_csv, help='Daily aggregation CSV directory.')
    parser.add_argument('--checkpoint-dir', default=default_checkpoint_dir, help='Checkpoint directory.')
    parser.add_argument('--trigger', '--trigger-interval', dest='trigger', default=DEFAULT_TRIGGER, help='Processing time trigger.')
    parser.add_argument('--available-now', action='store_true', help='Drain the files currently available and stop.')
    parser.add_argument('--max-files-per-trigger', type=int, default=20, help='How many parquet files to ingest per trigger.')
    parser.add_argument('--master', default=None, help='Spark master. Falls back to SPARK_MASTER or local[*].')
    parser.add_argument('--run-id-filter', default=None, help='Optional run_id filter applied before aggregation.')
    return parser


def run_streaming_aggregation(args, log_label: str) -> None:
    os.makedirs(args.input_dir, exist_ok=True)
    os.makedirs(args.output_parquet, exist_ok=True)
    os.makedirs(args.output_csv, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    spark_master = resolve_spark_master(args.master)
    spark_env = configure_spark_environment(extra_python_paths=[CURRENT_DIR, SRC_ROOT, UTILS_DIR])
    builder = (
        SparkSession.builder
        .appName(f'{log_label}StreamingDailyAggregations')
        .master(spark_master)
        .config('spark.sql.files.ignoreMissingFiles', 'true')
    )
    builder = apply_optional_hadoop_library_path(builder, spark_env)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel('WARN')

    print(f'[INFO] {log_label} aggregation Spark master: {spark_master}')
    print(f'[INFO] {log_label} aggregation input: {args.input_dir}')

    def refresh_daily_outputs(batch_df, batch_id: int):
        input_rows = batch_df.count()
        if input_rows == 0:
            print(f'[INFO] Aggregation batch {batch_id} {log_label}: empty trigger, skipping.')
            return

        full_predictions = spark.read.schema(PREDICTION_OUTPUT_SCHEMA).parquet(args.input_dir)
        if args.run_id_filter:
            full_predictions = full_predictions.filter(col('run_id') == args.run_id_filter)
        daily = build_daily_aggregation(full_predictions, generated_at=iso_utc_now())
        daily = daily.persist()

        try:
            output_rows = daily.count()
            if output_rows == 0:
                print(f'[WARN] Aggregation batch {batch_id} {log_label}: no daily rows to write.')
                return

            daily.write.mode('overwrite').parquet(args.output_parquet)
            daily.coalesce(1).write.mode('overwrite').option('header', True).csv(args.output_csv)
            print(
                f'[OK] Aggregation batch {batch_id} {log_label}: input_rows={input_rows}, '
                f'output_rows={output_rows}, parquet={args.output_parquet}'
            )
        finally:
            daily.unpersist()

    stream_df = (
        spark.readStream
        .schema(PREDICTION_OUTPUT_SCHEMA)
        .option('maxFilesPerTrigger', args.max_files_per_trigger)
        .parquet(args.input_dir)
    )

    trigger_options = {'availableNow': True} if args.available_now else {'processingTime': args.trigger}
    query = (
        stream_df.writeStream
        .foreachBatch(refresh_daily_outputs)
        .option('checkpointLocation', args.checkpoint_dir)
        .trigger(**trigger_options)
        .start()
    )

    print(f'[INFO] {log_label} stream aggregation query started. Stop with CTRL+C.')
    try:
        query.awaitTermination()
    finally:
        spark.stop()
