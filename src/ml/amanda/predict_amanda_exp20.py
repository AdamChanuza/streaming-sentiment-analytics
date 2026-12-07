import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


LABELS = ['negative', 'neutral', 'positive']
L2I = {label: i for i, label in enumerate(LABELS)}

NRC_EMOTIONS = [
    'anger', 'anticipation', 'disgust', 'fear',
    'joy', 'sadness', 'surprise', 'trust',
]

META_COLS = ['meta_like_log', 'meta_age_days', 'meta_is_edited']

ROOT = Path(__file__).resolve().parents[3]
UTILS_DIR = ROOT / 'src' / 'utils'
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from prediction_contracts import attach_unified_prediction_columns, build_default_run_id


DEFAULT_INPUT_PATH = str(ROOT / 'examples' / 'comments.jsonl')
DEFAULT_OUTPUT_PATH = str(ROOT / 'outputs' / 'runtime' / 'batch' / 'amanda_predictions_iphone17.csv')
MODEL_DIR = ROOT / '.local' / 'models' / 'ml' / 'amanda_exp20_final'

SK_MODEL_PATH = str(MODEL_DIR / 'sklearn_base_calibrated.joblib')
META_MODEL_PATH = str(MODEL_DIR / 'meta_model_logreg.joblib')
FASTTEXT_MODEL_PATH = str(MODEL_DIR / 'fasttext_model.bin')
CATBOOST_MODEL_PATH = str(MODEL_DIR / 'catboost_model.cbm')

_AMANDA_ARTIFACTS_CACHE = None


def clean_text(text: str) -> str:
    return (text or '').replace('\n', ' ').replace('\r', ' ').strip()


def vader_features(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    analyzer = SentimentIntensityAnalyzer()
    out = []
    for t in texts:
        v = analyzer.polarity_scores(t or '')
        out.append([v['neg'], v['neu'], v['pos'], v['compound']])
    return np.asarray(out, dtype=float)


def nrc_emotion_features(texts):
    from nrclex import NRCLex

    out = np.zeros((len(texts), len(NRC_EMOTIONS)), dtype=float)
    for i, t in enumerate(texts):
        s = (t or '').strip()
        if not s:
            continue
        lex = NRCLex(s)
        aff = lex.affect_frequencies or {}
        for j, emo in enumerate(NRC_EMOTIONS):
            out[i, j] = aff.get(emo, 0.0)
    return out


def _select_text(X):
    return X['text'].values


def _meta_features(X):
    return X[META_COLS].astype(float).values


def _transform_vader(texts):
    return vader_features(texts)


def _transform_nrc(texts):
    return nrc_emotion_features(texts)


def _transform_meta(X):
    return _meta_features(X)


def align_proba_to_labels(proba, classes_):
    aligned = np.zeros((proba.shape[0], len(LABELS)), dtype=float)
    class_to_idx = {str(c): i for i, c in enumerate(classes_)}
    for label, target_idx in L2I.items():
        if label in class_to_idx:
            aligned[:, target_idx] = proba[:, class_to_idx[label]]
    return aligned


def fasttext_predict_proba(model, texts):
    out = np.zeros((len(texts), len(LABELS)), dtype=float)
    for i, t in enumerate(texts):
        s = clean_text(t)
        labs, probs = model.predict(s, k=3)
        probs = np.asarray(probs, dtype=float)
        for lab, p in zip(labs, probs):
            l = lab.replace('__label__', '')
            if l in L2I:
                out[i, L2I[l]] = float(p)
    return out


def safe_to_datetime(series):
    return pd.to_datetime(series, errors='coerce', utc=True)


def prepare_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if 'text' not in df.columns:
        raise ValueError('Input data must contain column: text')
    df['text'] = df['text'].fillna('').astype(str)

    if 'meta_like_log' in df.columns:
        df['meta_like_log'] = pd.to_numeric(df['meta_like_log'], errors='coerce').fillna(0.0)
    elif 'like_count' in df.columns:
        likes = pd.to_numeric(df['like_count'], errors='coerce').fillna(0.0)
        df['meta_like_log'] = np.log1p(likes)
    elif 'likeCount' in df.columns:
        likes = pd.to_numeric(df['likeCount'], errors='coerce').fillna(0.0)
        df['meta_like_log'] = np.log1p(likes)
    else:
        df['meta_like_log'] = 0.0

    if 'meta_age_days' in df.columns:
        df['meta_age_days'] = pd.to_numeric(df['meta_age_days'], errors='coerce').fillna(0.0)
    else:
        df['meta_age_days'] = 0.0

    if 'meta_is_edited' in df.columns:
        df['meta_is_edited'] = pd.to_numeric(df['meta_is_edited'], errors='coerce').fillna(0.0)
    elif 'updatedAt' in df.columns and 'publishedAt' in df.columns:
        upd = safe_to_datetime(df['updatedAt'])
        pub = safe_to_datetime(df['publishedAt'])
        df['meta_is_edited'] = ((upd.notna()) & (pub.notna()) & (upd > pub)).astype(float)
    else:
        df['meta_is_edited'] = 0.0

    return df


def load_input(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing input file: {path}')

    ext = Path(path).suffix.lower()
    if ext == '.csv':
        df = pd.read_csv(path)
    elif ext in ['.jsonl', '.json']:
        with open(path, 'r', encoding='utf-8-sig') as handle:
            df = pd.read_json(handle, lines=True)
    else:
        raise ValueError(f'Unsupported input format: {ext}. Use .csv or .jsonl')

    if df.empty:
        raise ValueError('Input file loaded, but it contains 0 rows.')

    return df


def _register_pickled_helpers_for_joblib() -> None:
    main_module = sys.modules.get('__main__')
    if main_module is None:
        return

    helper_map = {
        '_select_text': _select_text,
        '_meta_features': _meta_features,
        '_transform_vader': _transform_vader,
        '_transform_nrc': _transform_nrc,
        '_transform_meta': _transform_meta,
        'vader_features': vader_features,
        'nrc_emotion_features': nrc_emotion_features,
        'clean_text': clean_text,
    }
    for name, fn in helper_map.items():
        setattr(main_module, name, fn)


def load_amanda_artifacts():
    _register_pickled_helpers_for_joblib()
    for p in [SK_MODEL_PATH, META_MODEL_PATH, FASTTEXT_MODEL_PATH, CATBOOST_MODEL_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f'Missing model artifact: {p}')

    from catboost import CatBoostClassifier

    cb_model = CatBoostClassifier()
    cb_model.load_model(CATBOOST_MODEL_PATH)

    return {
        'sk_model': joblib.load(SK_MODEL_PATH),
        'meta_model': joblib.load(META_MODEL_PATH),
        'ft_model': __import__('fasttext').load_model(FASTTEXT_MODEL_PATH),
        'cb_model': cb_model,
    }


def get_cached_amanda_artifacts():
    global _AMANDA_ARTIFACTS_CACHE
    if _AMANDA_ARTIFACTS_CACHE is None:
        _AMANDA_ARTIFACTS_CACHE = load_amanda_artifacts()
    return _AMANDA_ARTIFACTS_CACHE


def predict_dataframe(df_raw: pd.DataFrame, artifacts: dict | None = None) -> pd.DataFrame:
    if df_raw is None or df_raw.empty:
        raise ValueError('Input DataFrame is empty.')

    artifacts = artifacts or load_amanda_artifacts()
    df = prepare_meta_features(df_raw)

    X_df = df[['text'] + META_COLS].copy()
    X_txt = df['text'].values

    sk_model = artifacts['sk_model']
    meta_model = artifacts['meta_model']
    ft_model = artifacts['ft_model']
    cb_model = artifacts['cb_model']

    sk_proba_raw = sk_model.predict_proba(X_df)
    sk_classes = getattr(sk_model, 'classes_', LABELS)
    sk_proba = align_proba_to_labels(sk_proba_raw, sk_classes)

    ft_proba = fasttext_predict_proba(ft_model, X_txt)

    cb_proba_raw = cb_model.predict_proba(X_df)
    cb_classes = getattr(cb_model, 'classes_', LABELS)
    cb_proba = align_proba_to_labels(cb_proba_raw, cb_classes)

    Z = np.hstack([sk_proba, ft_proba, cb_proba])

    meta_proba_raw = meta_model.predict_proba(Z)
    meta_classes = getattr(meta_model, 'classes_', LABELS)
    meta_proba = align_proba_to_labels(meta_proba_raw, meta_classes)

    pred_idx = np.argmax(meta_proba, axis=1)
    pred_labels = [LABELS[i] for i in pred_idx]

    out = df_raw.copy()
    out['amanda_pred'] = pred_labels
    out['amanda_prob_negative'] = meta_proba[:, 0]
    out['amanda_prob_neutral'] = meta_proba[:, 1]
    out['amanda_prob_positive'] = meta_proba[:, 2]
    out['sk_pred'] = [LABELS[i] for i in np.argmax(sk_proba, axis=1)]
    out['ft_pred'] = [LABELS[i] for i in np.argmax(ft_proba, axis=1)]
    out['cb_pred'] = [LABELS[i] for i in np.argmax(cb_proba, axis=1)]
    return out


def predict_partition_amanda(df_raw: pd.DataFrame, artifacts: dict | None = None) -> pd.DataFrame:
    if df_raw is None or df_raw.empty:
        return df_raw.iloc[0:0].copy() if df_raw is not None else pd.DataFrame()
    active_artifacts = artifacts or get_cached_amanda_artifacts()
    return predict_dataframe(df_raw, artifacts=active_artifacts)


def save_predictions(df: pd.DataFrame, output_path: str) -> None:
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run AmandaML (legacy Amanda / EXP20) inference on a JSONL or CSV input file.'
    )
    parser.add_argument('--input', default=DEFAULT_INPUT_PATH, help='Path to input .jsonl or .csv file.')
    parser.add_argument('--output', default=DEFAULT_OUTPUT_PATH, help='Path to output predictions .csv file.')
    parser.add_argument('--run-id', default=None, help='Optional run identifier written to the unified schema.')
    return parser.parse_args()


def main(
    input_path: str = DEFAULT_INPUT_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
    run_id: str | None = None,
    processing_mode: str = 'batch',
    batch_id: int = 0,
):
    df_raw = load_input(input_path)
    print(f'[INFO] Input rows: {len(df_raw)}')
    print(f'[INFO] Input columns: {list(df_raw.columns)}')

    out = predict_dataframe(df_raw)
    out = attach_unified_prediction_columns(
        out,
        model_key='amanda',
        processing_mode=processing_mode,
        batch_id=batch_id,
        run_id=run_id or build_default_run_id(processing_mode, 'amanda'),
        source_file=input_path,
    )
    save_predictions(out, output_path)

    print('[OK] AmandaML inference finished.')
    print(f'[INFO] Output saved to: {output_path}')
    print(f"[INFO] Pred distribution: {out['amanda_pred'].value_counts().to_dict()}")
    return out


if __name__ == '__main__':
    args = parse_args()
    main(input_path=args.input, output_path=args.output, run_id=args.run_id)
