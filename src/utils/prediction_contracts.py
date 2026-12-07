from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd


MODEL_METADATA = {
    'amanda': {
        'model_name': 'AmandaML',
        'model_type': 'ML',
        'model_version': 'amanda_exp20_final',
        'model_family': 'amanda_exp20',
        'legacy_label_col': 'amanda_pred',
        'legacy_confidence_col': None,
        'legacy_prob_columns': {
            'prob_negative': 'amanda_prob_negative',
            'prob_neutral': 'amanda_prob_neutral',
            'prob_positive': 'amanda_prob_positive',
        },
        'event_time_candidates': ['published_at', 'publishedAt'],
        'artifact_hint': 'models/ml/amanda_exp20_final',
    },
    'dl': {
        'model_name': 'MorganaDL',
        'model_type': 'DL',
        'model_version': 'final_twitter_roberta_ls005',
        'model_family': 'dl_transformer',
        'legacy_label_col': 'dl_pred',
        'legacy_confidence_col': 'dl_confidence',
        'legacy_prob_columns': {
            'prob_negative': 'dl_prob_negative',
            'prob_neutral': 'dl_prob_neutral',
            'prob_positive': 'dl_prob_positive',
        },
        'event_time_candidates': ['published_at', 'created_utc', 'publishedAt'],
        'artifact_hint': 'models/dl/final_twitter_roberta_ls005',
    },
}

COMMON_PREDICTION_COLUMNS = [
    'run_id',
    'processing_mode',
    'model_name',
    'model_type',
    'model_version',
    'inference_mode',
    'batch_id',
    'comment_id',
    'text',
    'event_date',
    'predicted_label',
    'confidence',
    'prob_negative',
    'prob_neutral',
    'prob_positive',
    'processed_at',
    'source_file',
]

PREDICTION_OUTPUT_COLUMNS = COMMON_PREDICTION_COLUMNS + [
    'topic',
    'query',
    'ingested_at',
    'video_id',
    'author',
    'created_utc',
    'published_at',
    'publishedAt',
    'updatedAt',
    'like_count',
    'likeCount',
    'published_ts',
    'ingested_ts',
    'model_family',
    'model_artifact_name',
    'device_used',
    'text_inference_col',
    'amanda_pred',
    'amanda_prob_negative',
    'amanda_prob_neutral',
    'amanda_prob_positive',
    'sk_pred',
    'ft_pred',
    'cb_pred',
    'dl_pred',
    'dl_confidence',
    'dl_prob_negative',
    'dl_prob_neutral',
    'dl_prob_positive',
    'sentiment',
    'stream_batch_id',
    'stream_processed_at',
]

PREDICTION_FLOAT_COLUMNS = {
    'confidence',
    'prob_negative',
    'prob_neutral',
    'prob_positive',
    'amanda_prob_negative',
    'amanda_prob_neutral',
    'amanda_prob_positive',
    'dl_confidence',
    'dl_prob_negative',
    'dl_prob_neutral',
    'dl_prob_positive',
}

PREDICTION_INT_COLUMNS = {
    'batch_id',
    'like_count',
    'likeCount',
    'stream_batch_id',
}

PREDICTION_STRING_COLUMNS = set(PREDICTION_OUTPUT_COLUMNS) - PREDICTION_FLOAT_COLUMNS - PREDICTION_INT_COLUMNS

DAILY_AGGREGATION_COLUMNS = [
    'run_id',
    'processing_mode',
    'model_name',
    'model_type',
    'event_date',
    'n_comments',
    'negative_count',
    'neutral_count',
    'positive_count',
    'negative_pct',
    'neutral_pct',
    'positive_pct',
    'generated_at',
]

DAILY_AGGREGATION_ALIAS_COLUMNS = [
    'negative',
    'neutral',
    'positive',
    'pct_negative',
    'pct_neutral',
    'pct_positive',
]


def iso_utc_now() -> str:
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def build_default_run_id(processing_mode: str, model_key: str) -> str:
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return f'{processing_mode}-{model_key}-{stamp}'


def pick_timestamp(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for column in candidates:
        if column in df.columns:
            parsed = pd.to_datetime(df[column], errors='coerce', utc=True)
            if parsed.notna().any():
                return parsed
    return pd.Series([pd.NaT] * len(df), index=df.index, dtype='datetime64[ns, UTC]')


def _format_timestamp(series: pd.Series) -> pd.Series:
    return series.dt.strftime('%Y-%m-%dT%H:%M:%SZ').where(series.notna(), None)


def _format_event_date(series: pd.Series) -> pd.Series:
    return series.dt.strftime('%Y-%m-%d').where(series.notna(), None)


def _ensure_column(df: pd.DataFrame, column: str, value: Any = None) -> None:
    if column not in df.columns:
        df[column] = value


def _stringify(series: pd.Series) -> pd.Series:
    return series.map(lambda value: None if pd.isna(value) else str(value))


def _coerce_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors='coerce').astype('float64')


def _coerce_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors='coerce').astype('Int64')


def _series_or_default(df: pd.DataFrame, column: str, default: Any) -> pd.Series:
    if column in df.columns:
        return df[column]
    return pd.Series([default] * len(df), index=df.index)


def attach_unified_prediction_columns(
    df: pd.DataFrame,
    model_key: str,
    processing_mode: str,
    batch_id: int | None = None,
    run_id: str | None = None,
    processed_at: str | None = None,
    source_file: str | None = None,
    model_version: str | None = None,
    inference_mode: str | None = None,
) -> pd.DataFrame:
    if model_key not in MODEL_METADATA:
        raise ValueError(f'Unsupported model key: {model_key}')

    meta = MODEL_METADATA[model_key]
    out = df.copy()

    processed_at_value = processed_at or iso_utc_now()
    processed_at_ts = pd.to_datetime([processed_at_value], errors='coerce', utc=True)[0]
    published_ts = pick_timestamp(out, meta['event_time_candidates'])
    ingested_ts = pick_timestamp(out, ['ingested_at'])
    event_ts = published_ts.fillna(ingested_ts).fillna(processed_at_ts)

    existing_model_name = out['model_name'] if 'model_name' in out.columns else None

    out['run_id'] = run_id if run_id is not None else _series_or_default(out, 'run_id', None)
    out['processing_mode'] = processing_mode
    out['model_name'] = meta['model_name']
    out['model_type'] = meta['model_type']
    out['model_version'] = model_version or meta['model_version']
    out['inference_mode'] = inference_mode if inference_mode is not None else _series_or_default(out, 'inference_mode', None)
    out['batch_id'] = batch_id
    out['published_ts'] = _format_timestamp(published_ts)
    out['ingested_ts'] = _format_timestamp(ingested_ts)
    out['event_date'] = _format_event_date(event_ts)
    out['processed_at'] = processed_at_value
    out['stream_batch_id'] = batch_id
    out['stream_processed_at'] = processed_at_value
    out['model_family'] = meta['model_family']

    if source_file is not None:
        out['source_file'] = source_file
    elif 'source_file' not in out.columns:
        out['source_file'] = None

    if existing_model_name is not None:
        out['model_artifact_name'] = existing_model_name
    else:
        _ensure_column(out, 'model_artifact_name', meta['artifact_hint'])

    legacy_label_col = meta['legacy_label_col']
    if legacy_label_col in out.columns:
        out['predicted_label'] = _stringify(out[legacy_label_col])
    else:
        _ensure_column(out, 'predicted_label', None)

    for common_col, legacy_col in meta['legacy_prob_columns'].items():
        if legacy_col in out.columns:
            out[common_col] = _coerce_float(out[legacy_col])
        else:
            _ensure_column(out, common_col, None)

    confidence_col = meta['legacy_confidence_col']
    if confidence_col and confidence_col in out.columns:
        out['confidence'] = _coerce_float(out[confidence_col])
    else:
        probability_frame = out[['prob_negative', 'prob_neutral', 'prob_positive']].apply(
            pd.to_numeric,
            errors='coerce',
        )
        out['confidence'] = probability_frame.max(axis=1, skipna=True)

    out['sentiment'] = out['predicted_label']

    return conform_prediction_output_frame(out)


def conform_prediction_output_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for column in PREDICTION_OUTPUT_COLUMNS:
        _ensure_column(out, column, None)

    ordered = PREDICTION_OUTPUT_COLUMNS + [column for column in out.columns if column not in PREDICTION_OUTPUT_COLUMNS]
    out = out[ordered]

    for column in PREDICTION_STRING_COLUMNS:
        if column in out.columns:
            out[column] = _stringify(out[column])

    for column in PREDICTION_FLOAT_COLUMNS:
        if column in out.columns:
            out[column] = _coerce_float(out[column])

    for column in PREDICTION_INT_COLUMNS:
        if column in out.columns:
            out[column] = _coerce_int(out[column])

    return out


def build_daily_aggregation_frame(
    df: pd.DataFrame,
    model_key: str,
    processing_mode: str,
) -> pd.DataFrame:
    if model_key not in MODEL_METADATA:
        raise ValueError(f'Unsupported model key: {model_key}')

    meta = MODEL_METADATA[model_key]
    out = df.copy()
    label_col = 'predicted_label' if 'predicted_label' in out.columns else meta['legacy_label_col']
    if label_col not in out.columns:
        raise ValueError(f'Missing sentiment label column: {label_col}')

    if 'event_date' not in out.columns:
        event_ts = pick_timestamp(out, meta['event_time_candidates']).fillna(pick_timestamp(out, ['ingested_at']))
        out['event_date'] = _format_event_date(event_ts)

    out['run_id'] = _stringify(_series_or_default(out, 'run_id', build_default_run_id(processing_mode, model_key)))
    out['processing_mode'] = _stringify(_series_or_default(out, 'processing_mode', processing_mode)).fillna(processing_mode)
    out['model_name'] = _stringify(_series_or_default(out, 'model_name', meta['model_name'])).fillna(meta['model_name'])
    out['model_type'] = _stringify(_series_or_default(out, 'model_type', meta['model_type'])).fillna(meta['model_type'])
    out[label_col] = _stringify(out[label_col])

    filtered = out[out['event_date'].notna() & out[label_col].notna()].copy()
    if filtered.empty:
        return pd.DataFrame(columns=DAILY_AGGREGATION_COLUMNS + DAILY_AGGREGATION_ALIAS_COLUMNS)

    daily = (
        filtered.groupby(
            ['run_id', 'processing_mode', 'model_name', 'model_type', 'event_date', label_col],
            dropna=False,
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    for column in ['negative', 'neutral', 'positive']:
        if column not in daily.columns:
            daily[column] = 0

    daily['negative_count'] = daily['negative']
    daily['neutral_count'] = daily['neutral']
    daily['positive_count'] = daily['positive']
    daily['n_comments'] = daily['negative_count'] + daily['neutral_count'] + daily['positive_count']
    denominator = daily['n_comments'].replace({0: pd.NA})
    daily['negative_pct'] = (daily['negative_count'] / denominator).fillna(0.0)
    daily['neutral_pct'] = (daily['neutral_count'] / denominator).fillna(0.0)
    daily['positive_pct'] = (daily['positive_count'] / denominator).fillna(0.0)
    daily['pct_negative'] = daily['negative_pct']
    daily['pct_neutral'] = daily['neutral_pct']
    daily['pct_positive'] = daily['positive_pct']
    daily['generated_at'] = iso_utc_now()

    ordered = DAILY_AGGREGATION_COLUMNS + DAILY_AGGREGATION_ALIAS_COLUMNS
    return daily[ordered].sort_values(['run_id', 'model_name', 'event_date']).reset_index(drop=True)