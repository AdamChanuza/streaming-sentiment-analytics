import argparse
import os
import json
import tempfile
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from catboost import CatBoostClassifier
import fasttext
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nrclex import NRCLex


# =========================
# KONFIGURACJA
# =========================

RANDOM_STATE = 42
INNER_RANDOM_STATE = 123
CAL_METHOD = "sigmoid"
CAL_CV = 3
INNER_OOF_FOLDS = 5
SVD_COMPONENTS = 200

LABELS = ["negative", "neutral", "positive"]
L2I = {label: i for i, label in enumerate(LABELS)}
VALID = set(LABELS)

NRC_EMOTIONS = [
    "anger", "anticipation", "disgust", "fear",
    "joy", "sadness", "surprise", "trust"
]

META_COLS = ["meta_like_log", "meta_age_days", "meta_is_edited"]

CHAR_TFIDF = {
    "analyzer": "char",
    "ngram_range": (3, 5),
    "min_df": 2,
    "max_df": 0.9,
    "sublinear_tf": True,
    "norm": "l2",
}

FASTTEXT_CFG = {
    "loss": "softmax",
    "lr": 0.5,
    "epoch": 50,
    "wordNgrams": 2,
    "dim": 200,
    "minCount": 1,
    "minn": 3,
    "maxn": 6,
}

GOLD_META_PATH = Path(".local/data/processed/gold_v5_with_meta_features.csv")
PSEUDO_PATH = Path(".local/data/processed/pseudo_labeled_v3.csv")
UNLABELED_PATH = Path(".local/data/processed/unlabeled_pool.csv")


def add_data_arguments(parser):
    parser.add_argument("--gold", type=Path, default=GOLD_META_PATH)
    parser.add_argument("--pseudo", type=Path, default=PSEUDO_PATH)
    parser.add_argument("--unlabeled", type=Path, default=UNLABELED_PATH)


def clean_text(text: str) -> str:
    return (text or "").replace("\n", " ").replace("\r", " ").strip()


def vader_features(texts):
    analyzer = SentimentIntensityAnalyzer()
    out = []
    for t in texts:
        v = analyzer.polarity_scores(t or "")
        out.append([v["neg"], v["neu"], v["pos"], v["compound"]])
    return np.asarray(out, dtype=float)


def nrc_emotion_features(texts):
    out = np.zeros((len(texts), len(NRC_EMOTIONS)), dtype=float)
    for i, t in enumerate(texts):
        s = (t or "").strip()
        if not s:
            continue
        lex = NRCLex(s)
        aff = lex.affect_frequencies or {}
        for j, emo in enumerate(NRC_EMOTIONS):
            out[i, j] = aff.get(emo, 0.0)
    return out


def _select_text(X):
    return X["text"].values


def _meta_features(X):
    return X[META_COLS].astype(float).values


def _transform_vader(texts):
    return vader_features(texts)


def _transform_nrc(texts):
    return nrc_emotion_features(texts)


def _transform_meta(X):
    return _meta_features(X)


def make_sklearn_base():
    tfidf = Pipeline([
        ("sel", FunctionTransformer(_select_text, validate=False)),
        ("tfidf", TfidfVectorizer(**CHAR_TFIDF)),
        ("svd", TruncatedSVD(n_components=SVD_COMPONENTS, random_state=RANDOM_STATE)),
        ("scaler", StandardScaler()),
    ])

    vader = Pipeline([
        ("sel", FunctionTransformer(_select_text, validate=False)),
        ("feat", FunctionTransformer(_transform_vader, validate=False)),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    nrc = Pipeline([
        ("sel", FunctionTransformer(_select_text, validate=False)),
        ("feat", FunctionTransformer(_transform_nrc, validate=False)),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    meta = Pipeline([
        ("feat", FunctionTransformer(_transform_meta, validate=False)),
        ("scaler", StandardScaler(with_mean=False)),
    ])

    feats = FeatureUnion([
        ("tfidf_svd", tfidf),
        ("vader", vader),
        ("nrc", nrc),
        ("meta", meta),
    ])

    clf = LogisticRegression(max_iter=6000, class_weight="balanced")
    base = Pipeline([
        ("features", feats),
        ("clf", clf),
    ])

    cal_cv = StratifiedKFold(
        n_splits=CAL_CV,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    return CalibratedClassifierCV(
        estimator=base,
        method=CAL_METHOD,
        cv=cal_cv
    )


def make_catboost():
    return CatBoostClassifier(
        iterations=800,
        depth=6,
        learning_rate=0.05,
        loss_function="MultiClass",
        random_seed=RANDOM_STATE,
        verbose=False
    )


def align_proba_to_labels(proba, classes_):
    aligned = np.zeros((proba.shape[0], len(LABELS)), dtype=float)
    class_to_idx = {str(c): i for i, c in enumerate(classes_)}
    for label, target_idx in L2I.items():
        if label in class_to_idx:
            aligned[:, target_idx] = proba[:, class_to_idx[label]]
    return aligned


def sklearn_predict_proba_aligned(model, X_df):
    proba = model.predict_proba(X_df)
    classes_ = getattr(model, "classes_", LABELS)
    return align_proba_to_labels(proba, classes_)


def catboost_predict_proba_aligned(model, X_df):
    proba = model.predict_proba(X_df)
    classes_ = getattr(model, "classes_", LABELS)
    return align_proba_to_labels(proba, classes_)


def write_fasttext_train(path_txt: Path, X, y):
    with path_txt.open("w", encoding="utf-8", errors="ignore") as f:
        for text, lab in zip(X, y):
            s = clean_text(text)
            f.write(f"__label__{lab} {s}\n")


def fasttext_predict_proba(model, texts):
    out = np.zeros((len(texts), len(LABELS)), dtype=float)
    for i, t in enumerate(texts):
        s = clean_text(t)
        labs, probs = model.predict(s, k=3)
        probs = np.asarray(probs, dtype=float)
        for lab, p in zip(labs, probs):
            l = lab.replace("__label__", "")
            if l in L2I:
                out[i, L2I[l]] = float(p)
    return out


# =========================
# DANE
# =========================

def validate_required_columns(df: pd.DataFrame, required: list[str], source_name: str):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {source_name}: {missing}")


def load_gold_meta(gold_path=GOLD_META_PATH):
    if not os.path.exists(gold_path):
        raise FileNotFoundError(f"Missing: {gold_path}")

    df = pd.read_csv(gold_path)
    validate_required_columns(
        df,
        ["text", "target", "sentiment"] + META_COLS,
        "gold_v5_with_meta_features.csv"
    )

    df["target"] = df["target"].astype(str).str.lower().str.strip()
    df = df[df["target"] == "iphone"].copy()

    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["sentiment"].isin(VALID)].copy()

    df["text"] = df["text"].fillna("").astype(str)
    for c in META_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    return df


def load_pseudo_with_meta(pseudo_path=PSEUDO_PATH, unlabeled_path=UNLABELED_PATH):
    if not os.path.exists(pseudo_path):
        raise FileNotFoundError(f"Missing: {pseudo_path}")

    pseudo = pd.read_csv(pseudo_path)
    validate_required_columns(
        pseudo,
        ["text", "pseudo_label"],
        "pseudo_labeled_v3.csv"
    )

    pseudo["text"] = pseudo["text"].fillna("").astype(str)
    pseudo["pseudo_label"] = pseudo["pseudo_label"].astype(str).str.lower().str.strip()
    pseudo = pseudo[pseudo["pseudo_label"].isin(VALID)].copy()

    # Use zero for missing metadata.
    for c in META_COLS:
        pseudo[c] = 0.0

    # Optional metadata join for the pseudo-labeled records.
    if os.path.exists(unlabeled_path):
        try:
            ul = pd.read_csv(unlabeled_path)
            if "comment_id" in pseudo.columns and "comment_id" in ul.columns and all(c in ul.columns for c in META_COLS):
                ul2 = ul[["comment_id"] + META_COLS].copy()
                for c in META_COLS:
                    ul2[c] = pd.to_numeric(ul2[c], errors="coerce").fillna(0.0)

                pseudo = pseudo.merge(ul2, on="comment_id", how="left", suffixes=("", "_ul"))

                for c in META_COLS:
                    ul_col = f"{c}_ul"
                    if ul_col in pseudo.columns:
                        pseudo[c] = pseudo[ul_col].fillna(pseudo[c]).astype(float)
                        pseudo.drop(columns=[ul_col], inplace=True)
        except Exception as e:
            print(f"[WARN] Meta merge from unlabeled_pool failed, using zeros. Details: {e}")

    Xdf = pseudo[["text"] + META_COLS].copy()
    Xtxt = pseudo["text"].values
    y = pseudo["pseudo_label"].values

    return pseudo, Xdf, Xtxt, y


# =========================
# TRENING FINALNEJ AMANDY
# =========================

def build_oof_for_meta(Xdf_gold, Xtxt_gold, y_gold, Xdf_pseudo, Xtxt_pseudo, y_pseudo):
    inner = StratifiedKFold(n_splits=INNER_OOF_FOLDS, shuffle=True, random_state=INNER_RANDOM_STATE)

    oof_sk = np.zeros((len(y_gold), len(LABELS)), dtype=float)
    oof_ft = np.zeros((len(y_gold), len(LABELS)), dtype=float)
    oof_cb = np.zeros((len(y_gold), len(LABELS)), dtype=float)

    for fold_idx, (tr_in, te_in) in enumerate(inner.split(Xtxt_gold, y_gold), 1):
        Xdf_in_tr_gold = Xdf_gold.iloc[tr_in].reset_index(drop=True)
        Xdf_in_te_gold = Xdf_gold.iloc[te_in].reset_index(drop=True)
        Xtxt_in_tr_gold = Xtxt_gold[tr_in]
        Xtxt_in_te_gold = Xtxt_gold[te_in]
        y_in_tr_gold = y_gold[tr_in]

        # train = gold inner train + pseudo
        Xdf_in_tr = pd.concat([Xdf_in_tr_gold, Xdf_pseudo], ignore_index=True)
        Xtxt_in_tr = np.concatenate([Xtxt_in_tr_gold, Xtxt_pseudo])
        y_in_tr = np.concatenate([y_in_tr_gold, y_pseudo])

        # sklearn calibrated base
        sk_model = make_sklearn_base()
        sk_model.fit(Xdf_in_tr, y_in_tr)
        oof_sk[te_in] = sklearn_predict_proba_aligned(sk_model, Xdf_in_te_gold)

        # fastText
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.txt"
            write_fasttext_train(path, Xtxt_in_tr, y_in_tr)
            ft = fasttext.train_supervised(
                input=str(path),
                lr=FASTTEXT_CFG["lr"],
                epoch=FASTTEXT_CFG["epoch"],
                wordNgrams=FASTTEXT_CFG["wordNgrams"],
                dim=FASTTEXT_CFG["dim"],
                minCount=FASTTEXT_CFG["minCount"],
                minn=FASTTEXT_CFG["minn"],
                maxn=FASTTEXT_CFG["maxn"],
                loss=FASTTEXT_CFG["loss"],
                verbose=0,
            )
            oof_ft[te_in] = fasttext_predict_proba(ft, Xtxt_in_te_gold)

        # CatBoost
        cb = make_catboost()
        cb.fit(Xdf_in_tr, y_in_tr, text_features=["text"])
        oof_cb[te_in] = catboost_predict_proba_aligned(cb, Xdf_in_te_gold)

        print(f"[INFO] OOF fold {fold_idx}/{INNER_OOF_FOLDS} done.")

    Z_oof = np.hstack([oof_sk, oof_ft, oof_cb])
    return Z_oof


def main():
    parser = argparse.ArgumentParser(description="Train and export AmandaML using the EXP20 protocol.")
    add_data_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for all exported model files.")
    args = parser.parse_args()
    gold = load_gold_meta(args.gold)
    pseudo_df, Xdf_pseudo, Xtxt_pseudo, y_pseudo = load_pseudo_with_meta(args.pseudo, args.unlabeled)

    model_dir = args.output_dir
    model_dir.mkdir(parents=True, exist_ok=False)
    sklearn_path = model_dir / "sklearn_base_calibrated.joblib"
    meta_model_path = model_dir / "meta_model_logreg.joblib"
    fasttext_path = model_dir / "fasttext_model.bin"
    catboost_path = model_dir / "catboost_model.cbm"
    metadata_path = model_dir / "training_metadata.json"

    Xdf_gold = gold[["text"] + META_COLS].copy()
    Xtxt_gold = gold["text"].values
    y_gold = gold["sentiment"].values

    print(f"[INFO] Gold rows: {len(gold)}")
    print(f"[INFO] Pseudo rows: {len(pseudo_df)}")
    print(f"[INFO] Gold class dist: {gold['sentiment'].value_counts().to_dict()}")
    print(f"[INFO] Pseudo class dist: {pseudo_df['pseudo_label'].value_counts().to_dict()}")

    # Fit the meta-model on gold out-of-fold predictions. Pseudo-labels augment base training.
    Z_oof = build_oof_for_meta(
        Xdf_gold=Xdf_gold,
        Xtxt_gold=Xtxt_gold,
        y_gold=y_gold,
        Xdf_pseudo=Xdf_pseudo,
        Xtxt_pseudo=Xtxt_pseudo,
        y_pseudo=y_pseudo,
    )

    meta_model = LogisticRegression(max_iter=4000, class_weight="balanced")
    meta_model.fit(Z_oof, y_gold)

    # Refit the base models on the full gold and pseudo-labeled data.
    Xdf_full = pd.concat([Xdf_gold, Xdf_pseudo], ignore_index=True)
    Xtxt_full = np.concatenate([Xtxt_gold, Xtxt_pseudo])
    y_full = np.concatenate([y_gold, y_pseudo])

    print(f"[INFO] Final training rows total: {len(y_full)}")

    # sklearn base
    sk_full = make_sklearn_base()
    sk_full.fit(Xdf_full, y_full)

    # fastText full
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "train.txt"
        write_fasttext_train(path, Xtxt_full, y_full)
        ft_full = fasttext.train_supervised(
            input=str(path),
            lr=FASTTEXT_CFG["lr"],
            epoch=FASTTEXT_CFG["epoch"],
            wordNgrams=FASTTEXT_CFG["wordNgrams"],
            dim=FASTTEXT_CFG["dim"],
            minCount=FASTTEXT_CFG["minCount"],
            minn=FASTTEXT_CFG["minn"],
            maxn=FASTTEXT_CFG["maxn"],
            loss=FASTTEXT_CFG["loss"],
            verbose=0,
        )
        ft_full.save_model(str(fasttext_path))

    # CatBoost full
    cb_full = make_catboost()
    cb_full.fit(Xdf_full, y_full, text_features=["text"])
    cb_full.save_model(str(catboost_path))

    # Serialize the two sklearn components.
    joblib.dump(sk_full, sklearn_path)
    joblib.dump(meta_model, meta_model_path)

    metadata = {
        "experiment_name": "Amanda_EXP20_final",
        "dataset_gold_path": args.gold.name,
        "dataset_pseudo_path": args.pseudo.name,
        "dataset_unlabeled_path_for_meta_merge": args.unlabeled.name,
        "n_gold_rows": int(len(gold)),
        "n_pseudo_rows": int(len(pseudo_df)),
        "n_total_rows": int(len(y_full)),
        "target_filter": "target == 'iphone'",
        "valid_labels": LABELS,
        "meta_cols": META_COLS,
        "char_tfidf": CHAR_TFIDF,
        "svd_components": SVD_COMPONENTS,
        "calibration_method": CAL_METHOD,
        "calibration_cv": CAL_CV,
        "inner_oof_folds": INNER_OOF_FOLDS,
        "fasttext_cfg": FASTTEXT_CFG,
        "catboost_cfg": {
            "iterations": 800,
            "depth": 6,
            "learning_rate": 0.05,
            "loss_function": "MultiClass",
            "random_seed": RANDOM_STATE,
        },
        "meta_model": "LogisticRegression(max_iter=4000, class_weight='balanced')",
        "saved_artifacts": {
            "sklearn_base": sklearn_path.name,
            "fasttext_model": fasttext_path.name,
            "catboost_model": catboost_path.name,
            "meta_model": meta_model_path.name,
        },
        "training_date": datetime.now().isoformat(timespec="seconds"),
        "notes": ["The pseudo-label file is a fixed input to the EXP20 protocol."],
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n[OK] AmandaML final model saved.")
    print(f"[INFO] Gold rows: {len(gold)}")
    print(f"[INFO] Pseudo rows: {len(pseudo_df)}")
    print(f"[INFO] Total rows used for base models: {len(y_full)}")
    print(f"[INFO] sklearn base: {sklearn_path}")
    print(f"[INFO] fasttext model: {fasttext_path}")
    print(f"[INFO] catboost model: {catboost_path}")
    print(f"[INFO] meta model: {meta_model_path}")
    print(f"[INFO] metadata json: {metadata_path}")


if __name__ == "__main__":
    main()


