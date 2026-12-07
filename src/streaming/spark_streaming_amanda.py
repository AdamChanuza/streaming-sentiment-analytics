import argparse
import os
import sys
import time
from pathlib import Path

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql.functions import input_file_name


CURRENT_DIR = Path(__file__).resolve().parent
SRC_ROOT = CURRENT_DIR.parent
INFERENCE_DIR = SRC_ROOT / 'ml' / 'amanda'
UTILS_DIR = SRC_ROOT / 'utils'
for extra in [CURRENT_DIR, SRC_ROOT, INFERENCE_DIR, UTILS_DIR]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from predict_amanda_exp20 import predict_partition_amanda
from prediction_contracts import attach_unified_prediction_columns, build_default_run_id, iso_utc_now
from spark_runtime import apply_optional_hadoop_library_path, configure_spark_environment, resolve_spark_master
from streaming_contracts import PREDICTION_OUTPUT_SCHEMA, STREAM_INPUT_SCHEMA, append_runtime_metric


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = str(ROOT / 'outputs' / 'runtime' / 'input')
DEFAULT_OUTPUT_DIR = str(ROOT / 'outputs' / 'runtime' / 'streaming' / 'amanda' / 'predictions')
DEFAULT_CHECKPOINT_DIR = str(ROOT / 'outputs' / 'runtime' / 'checkpoints' / 'amanda' / 'predictions')
DEFAULT_METRICS_PATH = str(ROOT / 'outputs' / 'runtime' / 'streaming' / '_metrics' / 'streaming_runtime_metrics.csv')
DEFAULT_TRIGGER = '5 seconds'


def parse_args():
    parser = argparse.ArgumentParser(
        description='Spark Structured Streaming adapter for AmandaML with partitioned inference.'
    )
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR, help='Directory with incoming JSON/JSONL files.')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR, help='Directory for Amanda stream predictions parquet.')
    parser.add_argument('--checkpoint-dir', default=DEFAULT_CHECKPOINT_DIR, help='Checkpoint directory for the Amanda stream.')
    parser.add_argument('--metrics-path', default=DEFAULT_METRICS_PATH, help='CSV file for runtime metrics.')
    parser.add_argument('--trigger', '--trigger-interval', dest='trigger', default=DEFAULT_TRIGGER, help="Processing time trigger, e.g. '5 seconds'.")
    parser.add_argument('--available-now', action='store_true', help='Drain the files currently available and stop.')
    parser.add_argument('--max-files-per-trigger', type=int, default=1, help='How many files to ingest per trigger.')
    parser.add_argument('--num-partitions', type=int, default=None, help='Optional explicit repartition for every micro-batch.')
    parser.add_argument('--run-id', default=None, help='Optional run identifier stored in outputs and metrics.')
    parser.add_argument('--master', default=None, help='Spark master. Falls back to SPARK_MASTER or local[*].')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.input_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(Path(args.metrics_path).parent, exist_ok=True)

    if args.num_partitions is not None and args.num_partitions < 1:
        raise ValueError('--num-partitions must be >= 1 when provided.')

    run_id = args.run_id or build_default_run_id('streaming', 'amanda')
    spark_master = resolve_spark_master(args.master)
    spark_env = configure_spark_environment(
        extra_python_paths=[CURRENT_DIR, SRC_ROOT, INFERENCE_DIR, UTILS_DIR],
    )

    builder = (
        SparkSession.builder
        .appName('AmandaStreamingPartitioned')
        .master(spark_master)
        .config('spark.sql.execution.arrow.pyspark.enabled', 'true')
        .config('spark.python.worker.reuse', 'true')
    )
    if args.num_partitions:
        builder = builder.config('spark.sql.shuffle.partitions', str(args.num_partitions))
    builder = apply_optional_hadoop_library_path(builder, spark_env)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel('WARN')

    print(f'[INFO] AmandaML streaming run_id={run_id}')
    print(f'[INFO] Spark master: {spark_master}')
    print(f'[INFO] Output dir: {args.output_dir}')
    print(f'[INFO] Metrics path: {args.metrics_path}')

    def process_microbatch(batch_df, batch_id: int):
        batch_started = time.perf_counter()
        input_records = batch_df.count()
        if input_records == 0:
            print(f'[INFO] Batch {batch_id} AmandaML: empty micro-batch, skipping.')
            return

        prepared_input = batch_df
        if args.num_partitions:
            prepared_input = prepared_input.repartition(args.num_partitions)
        num_partitions = prepared_input.rdd.getNumPartitions()
        processed_at = iso_utc_now()

        prediction_started = time.perf_counter()

        def score_partitions(iterator):
            for pdf in iterator:
                if pdf is None or pdf.empty:
                    continue
                scored_pdf = predict_partition_amanda(pdf)
                yield attach_unified_prediction_columns(
                    scored_pdf,
                    model_key='amanda',
                    processing_mode='streaming',
                    batch_id=batch_id,
                    run_id=run_id,
                    processed_at=processed_at,
                )

        scored_df = prepared_input.mapInPandas(score_partitions, schema=PREDICTION_OUTPUT_SCHEMA)
        scored_df = scored_df.persist(StorageLevel.MEMORY_AND_DISK)

        try:
            output_records = scored_df.count()
            prediction_time = time.perf_counter() - prediction_started
            write_time = 0.0

            if output_records > 0:
                write_started = time.perf_counter()
                (
                    scored_df.write
                    .mode('append')
                    .partitionBy('event_date')
                    .parquet(args.output_dir)
                )
                write_time = time.perf_counter() - write_started
            else:
                print(f'[WARN] Batch {batch_id} AmandaML: no output rows after partition scoring.')

            total_time = time.perf_counter() - batch_started
            records_per_second = round(output_records / total_time, 4) if total_time > 0 else None
            append_runtime_metric(
                args.metrics_path,
                {
                    'run_id': run_id,
                    'model_name': 'AmandaML',
                    'model_type': 'ML',
                    'batch_id': int(batch_id),
                    'input_records': int(input_records),
                    'output_records': int(output_records),
                    'num_partitions': int(num_partitions),
                    'prediction_time_sec': round(prediction_time, 4),
                    'write_time_sec': round(write_time, 4),
                    'total_batch_time_sec': round(total_time, 4),
                    'records_per_second': records_per_second,
                    'processed_at': processed_at,
                },
            )
            print(
                f'[OK] Batch {batch_id} AmandaML: input={input_records}, output={output_records}, '
                f'partitions={num_partitions}, output_dir={args.output_dir}, total_sec={total_time:.4f}'
            )
        finally:
            scored_df.unpersist()

    raw_stream = (
        spark.readStream
        .schema(STREAM_INPUT_SCHEMA)
        .option('maxFilesPerTrigger', args.max_files_per_trigger)
        .json(args.input_dir)
        .withColumn('source_file', input_file_name())
    )

    trigger_options = {'availableNow': True} if args.available_now else {'processingTime': args.trigger}
    query = (
        raw_stream.writeStream
        .foreachBatch(process_microbatch)
        .option('checkpointLocation', args.checkpoint_dir)
        .trigger(**trigger_options)
        .start()
    )

    print('[INFO] AmandaML streaming query started. Stop with CTRL+C.')
    try:
        query.awaitTermination()
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
