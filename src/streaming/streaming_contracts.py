from __future__ import annotations

import csv
import os
from pathlib import Path

try:
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None

from pyspark.sql.functions import col, lit, when
from pyspark.sql.types import DoubleType, LongType, StringType, StructField, StructType

from prediction_contracts import DAILY_AGGREGATION_COLUMNS, PREDICTION_OUTPUT_COLUMNS, iso_utc_now


STREAM_INPUT_SCHEMA = StructType([
    StructField('topic', StringType(), True),
    StructField('query', StringType(), True),
    StructField('ingested_at', StringType(), True),
    StructField('video_id', StringType(), True),
    StructField('comment_id', StringType(), True),
    StructField('author', StringType(), True),
    StructField('created_utc', StringType(), True),
    StructField('published_at', StringType(), True),
    StructField('publishedAt', StringType(), True),
    StructField('updatedAt', StringType(), True),
    StructField('like_count', LongType(), True),
    StructField('likeCount', LongType(), True),
    StructField('text', StringType(), True),
])

PREDICTION_OUTPUT_SCHEMA = StructType([
    StructField('run_id', StringType(), True),
    StructField('processing_mode', StringType(), True),
    StructField('model_name', StringType(), True),
    StructField('model_type', StringType(), True),
    StructField('model_version', StringType(), True),
    StructField('inference_mode', StringType(), True),
    StructField('batch_id', LongType(), True),
    StructField('comment_id', StringType(), True),
    StructField('text', StringType(), True),
    StructField('event_date', StringType(), True),
    StructField('predicted_label', StringType(), True),
    StructField('confidence', DoubleType(), True),
    StructField('prob_negative', DoubleType(), True),
    StructField('prob_neutral', DoubleType(), True),
    StructField('prob_positive', DoubleType(), True),
    StructField('processed_at', StringType(), True),
    StructField('source_file', StringType(), True),
    StructField('topic', StringType(), True),
    StructField('query', StringType(), True),
    StructField('ingested_at', StringType(), True),
    StructField('video_id', StringType(), True),
    StructField('author', StringType(), True),
    StructField('created_utc', StringType(), True),
    StructField('published_at', StringType(), True),
    StructField('publishedAt', StringType(), True),
    StructField('updatedAt', StringType(), True),
    StructField('like_count', LongType(), True),
    StructField('likeCount', LongType(), True),
    StructField('published_ts', StringType(), True),
    StructField('ingested_ts', StringType(), True),
    StructField('model_family', StringType(), True),
    StructField('model_artifact_name', StringType(), True),
    StructField('device_used', StringType(), True),
    StructField('text_inference_col', StringType(), True),
    StructField('amanda_pred', StringType(), True),
    StructField('amanda_prob_negative', DoubleType(), True),
    StructField('amanda_prob_neutral', DoubleType(), True),
    StructField('amanda_prob_positive', DoubleType(), True),
    StructField('sk_pred', StringType(), True),
    StructField('ft_pred', StringType(), True),
    StructField('cb_pred', StringType(), True),
    StructField('dl_pred', StringType(), True),
    StructField('dl_confidence', DoubleType(), True),
    StructField('dl_prob_negative', DoubleType(), True),
    StructField('dl_prob_neutral', DoubleType(), True),
    StructField('dl_prob_positive', DoubleType(), True),
    StructField('sentiment', StringType(), True),
    StructField('stream_batch_id', LongType(), True),
    StructField('stream_processed_at', StringType(), True),
])

DAILY_AGGREGATION_SCHEMA = StructType([
    StructField('run_id', StringType(), True),
    StructField('processing_mode', StringType(), True),
    StructField('model_name', StringType(), True),
    StructField('model_type', StringType(), True),
    StructField('event_date', StringType(), True),
    StructField('n_comments', LongType(), True),
    StructField('negative_count', LongType(), True),
    StructField('neutral_count', LongType(), True),
    StructField('positive_count', LongType(), True),
    StructField('negative_pct', DoubleType(), True),
    StructField('neutral_pct', DoubleType(), True),
    StructField('positive_pct', DoubleType(), True),
    StructField('generated_at', StringType(), True),
    StructField('negative', LongType(), True),
    StructField('neutral', LongType(), True),
    StructField('positive', LongType(), True),
    StructField('pct_negative', DoubleType(), True),
    StructField('pct_neutral', DoubleType(), True),
    StructField('pct_positive', DoubleType(), True),
])

RUNTIME_METRIC_COLUMNS = [
    'run_id',
    'model_name',
    'model_type',
    'inference_mode',
    'batch_id',
    'input_records',
    'output_records',
    'num_partitions',
    'prediction_time_sec',
    'write_time_sec',
    'total_batch_time_sec',
    'records_per_second',
    'processed_at',
]


def build_daily_aggregation(df, generated_at: str | None = None):
    generated_at_value = generated_at or iso_utc_now()

    base = (
        df.filter(col('event_date').isNotNull() & col('predicted_label').isNotNull())
        .groupBy('run_id', 'processing_mode', 'model_name', 'model_type', 'event_date')
        .pivot('predicted_label', ['negative', 'neutral', 'positive'])
        .count()
        .fillna(0)
    )

    for label in ['negative', 'neutral', 'positive']:
        if label not in base.columns:
            base = base.withColumn(label, lit(0))

    daily = (
        base.withColumn('negative_count', col('negative'))
        .withColumn('neutral_count', col('neutral'))
        .withColumn('positive_count', col('positive'))
        .withColumn('n_comments', col('negative_count') + col('neutral_count') + col('positive_count'))
        .withColumn(
            'negative_pct',
            when(col('n_comments') > 0, col('negative_count') / col('n_comments')).otherwise(lit(0.0)),
        )
        .withColumn(
            'neutral_pct',
            when(col('n_comments') > 0, col('neutral_count') / col('n_comments')).otherwise(lit(0.0)),
        )
        .withColumn(
            'positive_pct',
            when(col('n_comments') > 0, col('positive_count') / col('n_comments')).otherwise(lit(0.0)),
        )
        .withColumn('pct_negative', col('negative_pct'))
        .withColumn('pct_neutral', col('neutral_pct'))
        .withColumn('pct_positive', col('positive_pct'))
        .withColumn('generated_at', lit(generated_at_value))
    )

    return daily.select(*DAILY_AGGREGATION_SCHEMA.fieldNames()).orderBy('run_id', 'model_name', 'event_date')


def append_runtime_metric(path: str | os.PathLike[str], row: dict) -> None:
    metric_path = Path(path)
    metric_path.parent.mkdir(parents=True, exist_ok=True)

    serializable_row = {column: row.get(column) for column in RUNTIME_METRIC_COLUMNS}

    with open(metric_path, 'a+', newline='', encoding='utf-8') as handle:
        _lock_file(handle)
        try:
            handle.seek(0, os.SEEK_END)
            is_empty = handle.tell() == 0
            writer = csv.DictWriter(handle, fieldnames=RUNTIME_METRIC_COLUMNS)
            if is_empty:
                writer.writeheader()
            writer.writerow(serializable_row)
            handle.flush()
        finally:
            _unlock_file(handle)


def _lock_file(handle) -> None:
    if msvcrt is None:
        return
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)


def _unlock_file(handle) -> None:
    if msvcrt is None:
        return
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def empty_prediction_frame():
    import pandas as pd

    return pd.DataFrame(columns=PREDICTION_OUTPUT_COLUMNS)