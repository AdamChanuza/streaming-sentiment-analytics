import os
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging


ROOT = Path(__file__).resolve().parents[3]
UTILS_DIR = ROOT / 'src' / 'utils'
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from prediction_contracts import attach_unified_prediction_columns, build_default_run_id


DEFAULT_MODEL_DIR = str(ROOT / '.local' / 'models' / 'dl' / 'final_twitter_roberta_ls005')
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_LENGTH = 256
_DL_ARTIFACTS_CACHE = {}


def resolve_model_dir(model_dir: str) -> str:
    model_path = Path(model_dir)
    if model_path.exists():
        return str(model_path)

    parent = model_path.parent
    if parent.exists():
        available = sorted(
            str(path) for path in parent.iterdir() if path.is_dir() and (path / 'config.json').exists()
        )
        if available:
            raise FileNotFoundError(
                f"Missing model directory: {model_dir}. Available model-like directories: {', '.join(available)}"
            )

    raise FileNotFoundError(f'Missing model directory: {model_dir}')


def resolve_device(device: str | None) -> str:
    if device in [None, 'auto']:
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available.')
    return device


def _resolve_label_names(model) -> list[str]:
    raw = getattr(model.config, 'id2label', None) or {}
    labels = []
    for idx in range(int(model.config.num_labels)):
        value = raw.get(idx, raw.get(str(idx), str(idx)))
        labels.append(str(value).strip().lower())
    return labels


def _probability_column(label: str) -> str:
    safe = ''.join(ch if ch.isalnum() else '_' for ch in label.strip().lower())
    while '__' in safe:
        safe = safe.replace('__', '_')
    safe = safe.strip('_') or 'label'
    return f'dl_prob_{safe}'


def _resolve_text_column(df: pd.DataFrame, requested: str) -> str:
    candidates = []
    for col in [requested, 'text_clean', 'text']:
        if col not in candidates:
            candidates.append(col)

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f'Input DataFrame must contain one of text columns: {candidates}. Available columns: {list(df.columns)}'
    )


def _prepare_transformer_runtime() -> None:
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    hf_logging.set_verbosity_error()
    try:
        hf_logging.disable_progress_bar()
    except AttributeError:
        pass
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def load_dl_artifacts(model_dir: str = DEFAULT_MODEL_DIR, device: str | None = None, local_files_only: bool = True):
    _prepare_transformer_runtime()
    resolved_model_dir = resolve_model_dir(model_dir)
    resolved_device = resolve_device(device)

    tokenizer = AutoTokenizer.from_pretrained(resolved_model_dir, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved_model_dir,
        local_files_only=local_files_only,
    )
    torch_device = torch.device(resolved_device)
    model.to(torch_device)
    model.eval()

    labels = _resolve_label_names(model)
    probability_columns = [_probability_column(label) for label in labels]
    model_name = getattr(model.config, '_name_or_path', None) or Path(resolved_model_dir).name

    return {
        'model_dir': resolved_model_dir,
        'model': model,
        'tokenizer': tokenizer,
        'device': torch_device,
        'device_name': resolved_device,
        'labels': labels,
        'probability_columns': probability_columns,
        'model_name': str(model_name),
        'model_type': 'dl_transformer',
    }


def get_cached_dl_artifacts(
    model_dir: str = DEFAULT_MODEL_DIR,
    device: str | None = None,
    local_files_only: bool = True,
):
    cache_key = (str(Path(model_dir).resolve()), resolve_device(device), bool(local_files_only))
    if cache_key not in _DL_ARTIFACTS_CACHE:
        _DL_ARTIFACTS_CACHE[cache_key] = load_dl_artifacts(
            model_dir=model_dir,
            device=device,
            local_files_only=local_files_only,
        )
    return _DL_ARTIFACTS_CACHE[cache_key]


def predict_dataframe(
    df: pd.DataFrame,
    artifacts=None,
    text_col: str = 'text_clean',
    id_col: str | None = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_dir: str = DEFAULT_MODEL_DIR,
    device: str | None = None,
    local_files_only: bool = True,
) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError('Input DataFrame is empty.')

    artifacts = artifacts or load_dl_artifacts(
        model_dir=model_dir,
        device=device,
        local_files_only=local_files_only,
    )

    out = df.copy()
    resolved_text_col = _resolve_text_column(out, text_col)
    texts = out[resolved_text_col].fillna('').astype(str).tolist()

    model = artifacts['model']
    tokenizer = artifacts['tokenizer']
    torch_device = artifacts['device']
    labels = artifacts['labels']
    probability_columns = artifacts['probability_columns']

    pred_labels = []
    pred_confidences = []
    probability_rows = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt',
        )
        encoded = {key: value.to(torch_device) for key, value in encoded.items()}
        with torch.inference_mode():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1)
            conf, idx = torch.max(probs, dim=-1)

        batch_probs = probs.detach().cpu().tolist()
        batch_idx = idx.detach().cpu().tolist()
        batch_conf = conf.detach().cpu().tolist()

        probability_rows.extend([[float(x) for x in row] for row in batch_probs])
        pred_labels.extend([labels[int(i)] for i in batch_idx])
        pred_confidences.extend([float(x) for x in batch_conf])

    out[resolved_text_col] = texts
    if id_col is not None and id_col not in out.columns:
        out[id_col] = None
    out['model_name'] = artifacts['model_name']
    out['model_type'] = artifacts['model_type']
    out['device_used'] = artifacts['device_name']
    out['text_inference_col'] = resolved_text_col
    out['dl_pred'] = pred_labels
    out['dl_confidence'] = pred_confidences

    for col_idx, col_name in enumerate(probability_columns):
        out[col_name] = [row[col_idx] for row in probability_rows]

    return out


def predict_partition_dl(
    df: pd.DataFrame,
    text_col: str = 'text_clean',
    id_col: str | None = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_dir: str = DEFAULT_MODEL_DIR,
    device: str | None = None,
    local_files_only: bool = True,
):
    if df is None or df.empty:
        return df.iloc[0:0].copy() if df is not None else pd.DataFrame()

    artifacts = get_cached_dl_artifacts(
        model_dir=model_dir,
        device=device,
        local_files_only=local_files_only,
    )
    return predict_dataframe(
        df=df,
        artifacts=artifacts,
        text_col=text_col,
        id_col=id_col,
        max_length=max_length,
        batch_size=batch_size,
    )


def attach_dl_unified_columns(
    df: pd.DataFrame,
    processing_mode: str,
    batch_id: int,
    run_id: str | None,
    source_file: str | None,
):
    return attach_unified_prediction_columns(
        df,
        model_key='dl',
        processing_mode=processing_mode,
        batch_id=batch_id,
        run_id=run_id or build_default_run_id(processing_mode, 'dl'),
        source_file=source_file,
    )
