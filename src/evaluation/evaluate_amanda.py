import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold


import fasttext

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "amanda"))
import train_final_amanda_exp20 as amanda_train

LABELS = list(amanda_train.LABELS)


def run_outer_cv(args) -> dict[str, Any]:
    gold = amanda_train.load_gold_meta(args.gold)
    pseudo_df, xdf_pseudo, xtxt_pseudo, y_pseudo = amanda_train.load_pseudo_with_meta(args.pseudo, args.unlabeled)

    xdf = gold[["text"] + amanda_train.META_COLS].copy()
    xtxt = gold["text"].values
    y = gold["sentiment"].values

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=amanda_train.RANDOM_STATE)
    fold_scores: list[float] = []
    all_true: list[str] = []
    all_pred: list[str] = []
    detailed_rows: list[dict[str, Any]] = []

    for fold_idx, (tr_outer, te_outer) in enumerate(outer.split(xtxt, y), 1):
        xdf_tr_gold = xdf.iloc[tr_outer].reset_index(drop=True)
        xdf_te = xdf.iloc[te_outer].reset_index(drop=True)
        xtxt_tr_gold = xtxt[tr_outer]
        xtxt_te = xtxt[te_outer]
        y_tr_gold = y[tr_outer]
        y_te = y[te_outer]

        z_oof = amanda_train.build_oof_for_meta(
            Xdf_gold=xdf_tr_gold,
            Xtxt_gold=xtxt_tr_gold,
            y_gold=y_tr_gold,
            Xdf_pseudo=xdf_pseudo,
            Xtxt_pseudo=xtxt_pseudo,
            y_pseudo=y_pseudo,
        )

        meta_model = LogisticRegression(max_iter=4000, class_weight="balanced")
        meta_model.fit(z_oof, y_tr_gold)

        xdf_tr = pd.concat([xdf_tr_gold, xdf_pseudo], ignore_index=True)
        xtxt_tr = np.concatenate([xtxt_tr_gold, xtxt_pseudo])
        y_tr = np.concatenate([y_tr_gold, y_pseudo])

        sk_full = amanda_train.make_sklearn_base()
        sk_full.fit(xdf_tr, y_tr)
        sk_te = amanda_train.sklearn_predict_proba_aligned(sk_full, xdf_te)

        with tempfile.TemporaryDirectory() as tmp:
            train_path = Path(tmp) / "train.txt"
            amanda_train.write_fasttext_train(train_path, xtxt_tr, y_tr)
            ft_full = fasttext.train_supervised(
                input=str(train_path),
                lr=amanda_train.FASTTEXT_CFG["lr"],
                epoch=amanda_train.FASTTEXT_CFG["epoch"],
                wordNgrams=amanda_train.FASTTEXT_CFG["wordNgrams"],
                dim=amanda_train.FASTTEXT_CFG["dim"],
                minCount=amanda_train.FASTTEXT_CFG["minCount"],
                minn=amanda_train.FASTTEXT_CFG["minn"],
                maxn=amanda_train.FASTTEXT_CFG["maxn"],
                loss=amanda_train.FASTTEXT_CFG["loss"],
                verbose=0,
            )
            ft_te = amanda_train.fasttext_predict_proba(ft_full, xtxt_te)

        cb_full = amanda_train.make_catboost()
        cb_full.fit(xdf_tr, y_tr, text_features=["text"])
        cb_te = amanda_train.catboost_predict_proba_aligned(cb_full, xdf_te)

        z_te = np.hstack([sk_te, ft_te, cb_te])
        pred = meta_model.predict(z_te)

        fold_macro_f1 = f1_score(y_te, pred, average="macro")
        fold_scores.append(float(fold_macro_f1))

        all_true.extend(y_te.tolist())
        all_pred.extend(pred.tolist())

        for true_label, pred_label in zip(y_te.tolist(), pred.tolist()):
            detailed_rows.append(
                {
                    "fold": fold_idx,
                    "y_true": true_label,
                    "y_pred": pred_label,
                }
            )

    all_true_arr = np.array(all_true)
    all_pred_arr = np.array(all_pred)

    metrics = {
        "accuracy": float(accuracy_score(all_true_arr, all_pred_arr)),
        "precision_macro": float(precision_score(all_true_arr, all_pred_arr, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(all_true_arr, all_pred_arr, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(all_true_arr, all_pred_arr, average="macro", zero_division=0)),
        "fold_macro_f1": fold_scores,
        "fold_macro_f1_mean": float(np.mean(fold_scores)),
        "fold_macro_f1_std": float(np.std(fold_scores)),
    }

    report = classification_report(
        all_true_arr,
        all_pred_arr,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
        output_dict=True,
    )
    conf = confusion_matrix(all_true_arr, all_pred_arr, labels=LABELS)

    return {
        "gold_rows": len(gold),
        "pseudo_rows": len(pseudo_df),
        "metrics": metrics,
        "classification_report": report,
        "confusion_matrix": conf,
        "predictions": pd.DataFrame(detailed_rows),
    }


def main():
    parser = argparse.ArgumentParser(description="Repeat the EXP20 nested cross-validation on authorized local data.")
    amanda_train.add_data_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = run_outer_cv(args)
    predictions = result.pop("predictions")
    predictions.to_csv(args.output_dir / "oof_labels.csv", index=False)
    result["confusion_matrix"] = result["confusion_matrix"].tolist()
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
