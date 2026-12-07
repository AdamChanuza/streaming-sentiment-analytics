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
INFERENCE_DIR = SRC_ROOT / 'dl' / 'final_model'
UTILS_DIR = SRC_ROOT / 'utils'
for extra in [CURRENT_DIR, SRC_ROOT, INFERENCE_DIR, UTILS_DIR]:
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from predict_dl_transformer import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_MODEL_DIR,
    get_cached_dl_artifacts,
    predict_dataframe,
    predict_partition_dl,
)
from prediction_contracts import attach_unified_prediction_columns, build_default_run_id, iso_utc_now
from spark_runtime import apply_optional_hadoop_library_path, configure_spark_environment, resolve_spark_master
from streaming_contracts import PREDICTION_OUTPUT_SCHEMA, STREAM_INPUT_SCHEMA, append_runtime_metric, empty_prediction_frame


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = str(ROOT / 'outputs' / 'runtime' / 'input')
DEFAULT_OUTPUT_DIR = str(ROOT / 'outputs' / 'runtime' / 'streaming' / 'dl' / 'predictions')
DEFAULT_CHECKPOINT_DIR = str(ROOT / 'outputs' / 'runtime' / 'checkpoints' / 'dl' / 'predictions')
DEFAULT_METRICS_PATH = str(ROOT / 'outputs' / 'runtime' / 'streaming' / '_metrics' / 'streaming_runtime_metrics.csv')
DEFAULT_TRIGGER = '5 seconds'
DEFAULT_BATCH_SIZE = 16
DEFAULT_DL_INFERENCE_MODE = 'driver_safe'
DRIVER_SAFE_MAX_BATCH_SIZE = 8
DRIVER_SAFE_MAX_CHUNK_ROWS = 128
DRIVER_SAFE_CHUNK_MULTIPLIER = 8


def parse_args():
    parser = argparse.ArgumentParser(
        description='Spark Structured Streaming adapter for MorganaDL with a stable driver_safe path and experimental partitioned path.'
    )
    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR, help='Directory with incoming JSON/JSONL files.')
    parser.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR, help='Directory for DL stream predictions parquet.')
    parser.add_argument('--checkpoint-dir', default=DEFAULT_CHECKPOINT_DIR, help='Checkpoint directory for the DL stream.')
    parser.add_argument('--metrics-path', default=DEFAULT_METRICS_PATH, help='CSV file for runtime metrics.')
    parser.add_argument('--model-dir', default=DEFAULT_MODEL_DIR, help='Directory with the final DL model.')
    parser.add_argument('--text-col', default='text', help='Preferred text column used in transformer inference.')
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE, help='Transformer inference batch size.')
    parser.add_argument('--max-length', type=int, default=DEFAULT_MAX_LENGTH, help='Tokenizer max length.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument(
        '--dl-inference-mode',
        choices=['partitioned', 'driver_safe'],
        default=DEFAULT_DL_INFERENCE_MODE,
        help='driver_safe keeps the transformer on the driver for local Windows stability; partitioned keeps the experimental Spark worker path.',
    )
    parser.add_argument('--trigger', '--trigger-interval', dest='trigger', default=DEFAULT_TRIGGER, help="Processing time trigger, e.g. '5 seconds'.")
    parser.add_argument('--available-now', action='store_true', help='Drain the files currently available and stop.')
    parser.add_argument('--max-files-per-trigger', type=int, default=1, help='How many files to ingest per trigger.')
    parser.add_argument('--num-partitions', type=int, default=None, help='Optional explicit repartition for every micro-batch.')
    parser.add_argument('--run-id', default=None, help='Optional run identifier stored in outputs and metrics.')
    parser.add_argument('--master', default=None, help='Spark master. Falls back to SPARK_MASTER or local[*].')
    return parser.parse_args()


def resolve_driver_safe_batch_size(requested_batch_size: int) -> int:
    return max(1, min(requested_batch_size, DRIVER_SAFE_MAX_BATCH_SIZE))


def resolve_driver_safe_chunk_size(transformer_batch_size: int) -> int:
    return max(transformer_batch_size, min(DRIVER_SAFE_MAX_CHUNK_ROWS, transformer_batch_size * DRIVER_SAFE_CHUNK_MULTIPLIER))


def iter_pandas_chunks(df, chunk_size: int):
    for start in range(0, len(df), chunk_size):
        yield df.iloc[start:start + chunk_size].copy()


def pandas_records_for_spark(df):
    import pandas as pd

    sanitized = df.astype(object).where(pd.notna(df), None)
    return sanitized.to_dict('records')


def main():
    args = parse_args()
    os.makedirs(args.input_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(Path(args.metrics_path).parent, exist_ok=True)

    if args.num_partitions is not None and args.num_partitions < 1:
        raise ValueError('--num-partitions must be >= 1 when provided.')
    if args.batch_size < 1:
        raise ValueError('--batch-size must be >= 1.')

    run_id = args.run_id or build_default_run_id('streaming', 'dl')
    spark_master = resolve_spark_master(args.master)
    spark_env = configure_spark_environment(
        extra_python_paths=[CURRENT_DIR, SRC_ROOT, INFERENCE_DIR, UTILS_DIR],
    )

    builder = (
        SparkSession.builder
        .appName('MorganaStreamingControlled')
        .master(spark_master)
        .config('spark.python.worker.reuse', 'true')
        .config('spark.sql.execution.arrow.pyspark.enabled', 'false')
    )
    if args.num_partitions:
        builder = builder.config('spark.sql.shuffle.partitions', str(args.num_partitions))
    builder = apply_optional_hadoop_library_path(builder, spark_env)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel('WARN')

    print(f'[INFO] MorganaDL streaming run_id={run_id}')
    print(f'[INFO] Spark master: {spark_master}')
    print(f'[INFO] Output dir: {args.output_dir}')
    print(f'[INFO] Metrics path: {args.metrics_path}')
    print(f'[INFO] Requested DL batch_size={args.batch_size}, device={args.device}')
    if args.dl_inference_mode == 'driver_safe':
        print('[INFO] DL inference strategy: driver_safe (driver-local pandas micro-batches with controlled transformer chunking).')
    else:
        print('[INFO] DL inference strategy: partitioned (experimental Spark worker mapPartitions path).')

    def process_microbatch(batch_df, batch_id: int):
        batch_started = time.perf_counter()
        input_records = batch_df.count()
        if input_records == 0:
            print(f'[INFO] Batch {batch_id} MorganaDL: empty micro-batch, skipping.')
            return

        prepared_input = batch_df
        if args.num_partitions:
            prepared_input = prepared_input.repartition(args.num_partitions)
        num_partitions = prepared_input.rdd.getNumPartitions()
        processed_at = iso_utc_now()
        spark_session = batch_df.sparkSession
        prediction_started = time.perf_counter()

        if args.dl_inference_mode == 'driver_safe':
            import pandas as pd

            transformer_batch_size = resolve_driver_safe_batch_size(args.batch_size)
            if transformer_batch_size != args.batch_size:
                print(
                    f'[WARN] Batch {batch_id} MorganaDL driver_safe: capping transformer batch_size '
                    f'from {args.batch_size} to {transformer_batch_size} for stability.'
                )
            chunk_size = resolve_driver_safe_chunk_size(transformer_batch_size)
            input_pdf = prepared_input.toPandas()

            if input_pdf.empty:
                scored_pdf = empty_prediction_frame()
            else:
                driver_artifacts = get_cached_dl_artifacts(
                    model_dir=args.model_dir,
                    device=args.device,
                    local_files_only=True,
                )
                scored_chunks = []
                total_chunks = (len(input_pdf) + chunk_size - 1) // chunk_size
                for chunk_index, chunk_pdf in enumerate(iter_pandas_chunks(input_pdf, chunk_size), start=1):
                    print(
                        f'[INFO] Batch {batch_id} MorganaDL driver_safe chunk {chunk_index}/{total_chunks}: '
                        f'rows={len(chunk_pdf)}'
                    )
                    scored_chunk = predict_dataframe(
                        chunk_pdf,
                        artifacts=driver_artifacts,
                        text_col=args.text_col,
                        max_length=args.max_length,
                        batch_size=transformer_batch_size,
                    )
                    scored_chunk = attach_unified_prediction_columns(
                        scored_chunk,
                        model_key='dl',
                        processing_mode='streaming',
                        batch_id=batch_id,
                        run_id=run_id,
                        processed_at=processed_at,
                        inference_mode='driver_safe',
                    )
                    scored_chunks.append(scored_chunk)

                scored_pdf = empty_prediction_frame() if not scored_chunks else pd.concat(scored_chunks, ignore_index=True)

            prediction_time = time.perf_counter() - prediction_started
            output_records = int(len(scored_pdf.index))
            write_time = 0.0

            if output_records > 0:
                write_started = time.perf_counter()
                (
                    spark_session.createDataFrame(pandas_records_for_spark(scored_pdf), schema=PREDICTION_OUTPUT_SCHEMA)
                    .write
                    .mode('append')
                    .partitionBy('event_date')
                    .parquet(args.output_dir)
                )
                write_time = time.perf_counter() - write_started
            else:
                print(f'[WARN] Batch {batch_id} MorganaDL driver_safe: no output rows after scoring.')

            total_time = time.perf_counter() - batch_started
            records_per_second = round(output_records / total_time, 4) if total_time > 0 else None
            append_runtime_metric(
                args.metrics_path,
                {
                    'run_id': run_id,
                    'model_name': 'MorganaDL',
                    'model_type': 'DL',
                    'inference_mode': 'driver_safe',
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
                f'[OK] Batch {batch_id} MorganaDL driver_safe: input={input_records}, output={output_records}, '
                f'partitions={num_partitions}, chunk_rows={chunk_size}, transformer_batch_size={transformer_batch_size}, '
                f'output_dir={args.output_dir}, total_sec={total_time:.4f}'
            )
            return

        def score_partition_rows(rows_iter):
            import pandas as pd

            rows = []
            for row in rows_iter:
                if hasattr(row, 'asDict'):
                    rows.append(row.asDict(recursive=True))
                else:
                    rows.append(dict(row))

            if not rows:
                return iter([])

            partition_pdf = pd.DataFrame(rows)
            scored_pdf = predict_partition_dl(
                partition_pdf,
                text_col=args.text_col,
                max_length=args.max_length,
                batch_size=args.batch_size,
                model_dir=args.model_dir,
                device=args.device,
                local_files_only=True,
            )
            scored_pdf = attach_unified_prediction_columns(
                scored_pdf,
                model_key='dl',
                processing_mode='streaming',
                batch_id=batch_id,
                run_id=run_id,
                processed_at=processed_at,
                inference_mode='partitioned',
            )
            return iter(scored_pdf.to_dict('records'))

        scored_rdd = prepared_input.rdd.mapPartitions(score_partition_rows)
        scored_df = spark_session.createDataFrame(scored_rdd, schema=PREDICTION_OUTPUT_SCHEMA)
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
                print(f'[WARN] Batch {batch_id} MorganaDL partitioned: no output rows after partition scoring.')

            total_time = time.perf_counter() - batch_started
            records_per_second = round(output_records / total_time, 4) if total_time > 0 else None
            append_runtime_metric(
                args.metrics_path,
                {
                    'run_id': run_id,
                    'model_name': 'MorganaDL',
                    'model_type': 'DL',
                    'inference_mode': 'partitioned',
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
                f'[OK] Batch {batch_id} MorganaDL partitioned: input={input_records}, output={output_records}, '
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

    print('[INFO] MorganaDL streaming query started. Stop with CTRL+C.')
    try:
        query.awaitTermination()
    finally:
        spark.stop()


if __name__ == '__main__':
    main()