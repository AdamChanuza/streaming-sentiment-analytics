import argparse
import inspect
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


SEED = 42
N_SPLITS = 3
EPOCHS = 6
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
TRAIN_BATCH = 8
EVAL_BATCH = 16
GRAD_ACCUM = 2
MAX_LEN = 192
PATIENCE = 1

DATA_PATH = r".local/data/annotated/gold_v5_annotation.csv"
PSEUDO_PATH = r".local/data/processed/pseudo_labeled_v3.csv"
SEP = ";"
TEXT_COL = "text"
LABEL_COL = "sentiment"
TARGET_COL = "target"
FILTER_IPHONE_ONLY = True
MODEL_NAME = "roberta-base"
OUT_DIR = r"outputs/runtime/training/morgana"
FINAL_MODEL_SUBDIR = "final_model"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Controlled DL experiment runner for the active transformer comparison path."
    )
    parser.add_argument("--experiment-name", default="dl_roberta_experiment")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--pseudo-path", default=PSEUDO_PATH)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--warmup-ratio", type=float, default=WARMUP_RATIO)
    parser.add_argument("--train-batch", type=int, default=TRAIN_BATCH)
    parser.add_argument("--eval-batch", type=int, default=EVAL_BATCH)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--sep", default=SEP)
    parser.add_argument("--filter-iphone-only", action="store_true", default=FILTER_IPHONE_ONLY)
    parser.add_argument("--no-filter-iphone-only", dest="filter_iphone_only", action="store_false")
    parser.add_argument("--weighted-loss", action="store_true", default=False)
    parser.add_argument("--loss-type", choices=["ce", "weighted_ce", "focal", "weighted_focal"], default=None)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--use-pseudo", action="store_true", default=False)
    parser.add_argument("--normalize-text", action="store_true", default=False)
    parser.add_argument("--freeze-embeddings", action="store_true", default=False)
    parser.add_argument("--disable-fp16", action="store_true", default=False)
    parser.add_argument("--balanced-sampler", action="store_true", default=False)
    parser.add_argument("--train-final-model", action="store_true", default=False)
    parser.add_argument("--use-safetensors", action="store_true", default=False)
    parser.add_argument("--local-files-only", action="store_true", default=False)
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def clean_text(text: str) -> str:
    if text is None:
        return ""
    return str(text).replace("\n", " ").replace("\r", " ").replace("\t", " ").strip()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}


def prepare_dataframe(args) -> pd.DataFrame:
    df = pd.read_csv(args.data_path, sep=args.sep, encoding="utf-8-sig")
    df = df.dropna(subset=[TEXT_COL, LABEL_COL, TARGET_COL]).copy()

    if args.filter_iphone_only:
        df = df[df[TARGET_COL].astype(str).str.lower().eq("iphone")].copy()

    df[TEXT_COL] = df[TEXT_COL].astype(str)
    if args.normalize_text:
        df[TEXT_COL] = df[TEXT_COL].map(clean_text)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.lower().str.strip()
    return df


def prepare_pseudo_dataframe(args) -> pd.DataFrame | None:
    if not args.use_pseudo:
        return None
    if not os.path.exists(args.pseudo_path):
        raise FileNotFoundError(f"Missing pseudo dataset: {args.pseudo_path}")

    pseudo = pd.read_csv(args.pseudo_path)
    required = [TEXT_COL, "pseudo_label"]
    missing = [col for col in required if col not in pseudo.columns]
    if missing:
        raise ValueError(f"Missing pseudo columns: {missing}")

    pseudo = pseudo.dropna(subset=[TEXT_COL, "pseudo_label"]).copy()
    pseudo[TEXT_COL] = pseudo[TEXT_COL].astype(str)
    if args.normalize_text:
        pseudo[TEXT_COL] = pseudo[TEXT_COL].map(clean_text)
    pseudo["pseudo_label"] = pseudo["pseudo_label"].astype(str).str.lower().str.strip()
    return pseudo


def tokenize_dataset(tokenizer, texts, labels, max_len: int) -> Dataset:
    ds = Dataset.from_dict({"text": texts, "label": labels.tolist()})

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_len)

    ds = ds.map(tok, batched=True, remove_columns=["text"])
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return ds


def make_class_weights(y_train: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def resolve_loss_type(args) -> str:
    if args.loss_type is not None:
        return args.loss_type
    return "weighted_ce" if args.weighted_loss else "ce"


def should_use_class_weights(loss_type: str) -> bool:
    return "weighted" in loss_type


def configure_embedding_trainability(model, freeze_embeddings: bool):
    if not freeze_embeddings:
        return

    embeddings_module = None
    for attr in ["roberta", "deberta", "deberta_v2", "bert"]:
        base = getattr(model, attr, None)
        if base is not None and hasattr(base, "embeddings"):
            embeddings_module = base.embeddings
            break

    if embeddings_module is None and hasattr(model, "base_model") and hasattr(model.base_model, "embeddings"):
        embeddings_module = model.base_model.embeddings

    if embeddings_module is None:
        raise AttributeError("Could not locate embeddings module for freeze_embeddings option.")

    for param in embeddings_module.parameters():
        param.requires_grad = False


class WeightedTrainer(Trainer):
    def __init__(
        self,
        class_weights: torch.Tensor | None,
        loss_type: str,
        focal_gamma: float,
        label_smoothing: float,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing

    def build_target_distribution(self, labels: torch.Tensor, n_classes: int, device: torch.device) -> torch.Tensor:
        smoothing = float(self.label_smoothing)
        if smoothing <= 0.0:
            return F.one_hot(labels, num_classes=n_classes).to(dtype=torch.float32, device=device)

        if n_classes < 2:
            raise ValueError("Label smoothing requires at least 2 classes.")

        smooth_value = smoothing / (n_classes - 1)
        target = torch.full((labels.size(0), n_classes), smooth_value, dtype=torch.float32, device=device)
        target.scatter_(1, labels.unsqueeze(1), 1.0 - smoothing)
        return target

    def compute_classification_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        target = self.build_target_distribution(labels, n_classes=logits.size(-1), device=logits.device)

        per_sample_loss = -(target * log_probs).sum(dim=-1)
        if self.class_weights is not None:
            sample_weights = (target * self.class_weights.to(logits.device)).sum(dim=-1)
            per_sample_loss = per_sample_loss * sample_weights

        if "focal" in self.loss_type:
            pt = (probs * target).sum(dim=-1).clamp(min=1e-8, max=1.0)
            focal_factor = torch.pow(1.0 - pt, self.focal_gamma)
            per_sample_loss = focal_factor * per_sample_loss

        return per_sample_loss.mean()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.get("logits")
        loss = self.compute_classification_loss(logits, labels)
        return (loss, outputs) if return_outputs else loss



class BalancedSamplerTrainerMixin:
    def get_train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        labels = self.train_dataset["label"]
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        else:
            labels = np.asarray(labels)

        class_counts = np.bincount(labels, minlength=int(labels.max()) + 1).astype(np.float64)
        class_counts = np.maximum(class_counts, 1.0)
        sample_weights = 1.0 / class_counts[labels]
        sample_weights = torch.tensor(sample_weights, dtype=torch.double)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        collate_fn = self.data_collator
        if collate_fn is None:
            collate_fn = self.default_data_collator

        return DataLoader(
            self.train_dataset,
            batch_size=self._train_batch_size,
            sampler=sampler,
            collate_fn=collate_fn,
            drop_last=self.args.dataloader_drop_last,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


class BalancedSamplerTrainer(BalancedSamplerTrainerMixin, Trainer):
    pass


class BalancedSamplerWeightedTrainer(BalancedSamplerTrainerMixin, WeightedTrainer):
    pass


def build_training_arguments(args, output_dir: str, has_cuda: bool, *, evaluate: bool = True):
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "evaluation_strategy" if "evaluation_strategy" in ta_params else "eval_strategy"
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch,
        per_device_eval_batch_size=args.eval_batch,
        gradient_accumulation_steps=args.grad_accum,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        save_strategy="epoch",
        load_best_model_at_end=evaluate,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_strategy="steps",
        logging_steps=25,
        save_total_limit=1,
        report_to="none",
        fp16=bool(has_cuda and not args.disable_fp16),
        seed=args.seed,
        **{eval_key: "epoch" if evaluate else "no"},
    )


def make_trainer(args, model, train_dataset, eval_dataset, data_collator, class_weights, training_args):
    if args.balanced_sampler:
        trainer_cls = BalancedSamplerWeightedTrainer if args.loss_type != "ce" or args.label_smoothing > 0 else BalancedSamplerTrainer
    else:
        trainer_cls = WeightedTrainer if args.loss_type != "ce" or args.label_smoothing > 0 else Trainer
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=args.patience)],
    }
    if issubclass(trainer_cls, WeightedTrainer):
        trainer_kwargs["class_weights"] = class_weights if should_use_class_weights(args.loss_type) else None
        trainer_kwargs["loss_type"] = args.loss_type
        trainer_kwargs["focal_gamma"] = args.focal_gamma
        trainer_kwargs["label_smoothing"] = args.label_smoothing
    return trainer_cls(**trainer_kwargs)


def train_full_model(args, tokenizer, label2id, id2label, texts, labels):
    final_dir = Path(args.out_dir) / FINAL_MODEL_SUBDIR
    final_dir.mkdir(parents=True, exist_ok=True)

    ds_train = tokenize_dataset(tokenizer, texts, labels, args.max_len)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
        local_files_only=args.local_files_only,
        use_safetensors=args.use_safetensors,
    )
    configure_embedding_trainability(model, args.freeze_embeddings)

    train_args = build_training_arguments(args, str(final_dir), torch.cuda.is_available(), evaluate=False)

    if args.balanced_sampler:
        trainer_cls = BalancedSamplerWeightedTrainer if args.loss_type != "ce" or args.label_smoothing > 0 else BalancedSamplerTrainer
    else:
        trainer_cls = WeightedTrainer if args.loss_type != "ce" or args.label_smoothing > 0 else Trainer
    trainer_kwargs = {
        "model": model,
        "args": train_args,
        "train_dataset": ds_train,
        "eval_dataset": None,
        "data_collator": DataCollatorWithPadding(tokenizer=tokenizer),
        "compute_metrics": compute_metrics,
    }
    if issubclass(trainer_cls, WeightedTrainer):
        trainer_kwargs["class_weights"] = (
            make_class_weights(labels, n_classes=len(label2id)) if should_use_class_weights(args.loss_type) else None
        )
        trainer_kwargs["loss_type"] = args.loss_type
        trainer_kwargs["focal_gamma"] = args.focal_gamma
        trainer_kwargs["label_smoothing"] = args.label_smoothing

    trainer = trainer_cls(**trainer_kwargs)
    trainer.train()
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return str(final_dir)


def main():
    args = parse_args()
    args.loss_type = resolve_loss_type(args)
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=False)

    print("Loading data:", args.data_path)
    df = prepare_dataframe(args)
    print("Rows:", len(df))
    print("Class dist:", df[LABEL_COL].value_counts().to_dict())

    le = LabelEncoder()
    y = le.fit_transform(df[LABEL_COL].values)
    texts = df[TEXT_COL].values.tolist()

    pseudo = prepare_pseudo_dataframe(args)

    label2id = {c: int(i) for i, c in enumerate(le.classes_)}
    id2label = {int(i): c for i, c in enumerate(le.classes_)}
    print("Labels mapping:", label2id)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    has_cuda = torch.cuda.is_available()
    print("CUDA available:", has_cuda)
    print("Model:", args.model_name)
    print("Weighted loss:", args.weighted_loss)
    print("Loss type:", args.loss_type)
    print("Focal gamma:", args.focal_gamma)
    print("Label smoothing:", args.label_smoothing)
    print("Freeze embeddings:", args.freeze_embeddings)
    print("Disable fp16:", args.disable_fp16)
    print("Use safetensors:", args.use_safetensors)
    print("Use pseudo labels:", args.use_pseudo)
    print("Normalize text:", args.normalize_text)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    fold_scores = []
    fold_metrics = []
    oof_true = []
    oof_pred = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        print(f"\n=== Fold {fold}/{args.n_splits} ===")

        x_train = [texts[i] for i in tr_idx]
        y_train = y[tr_idx]
        x_valid = [texts[i] for i in va_idx]
        y_valid = y[va_idx]

        if pseudo is not None:
            x_train = x_train + pseudo[TEXT_COL].tolist()
            y_train = np.concatenate([y_train, le.transform(pseudo["pseudo_label"].values)])

        ds_train = tokenize_dataset(tokenizer, x_train, y_train, args.max_len)
        ds_valid = tokenize_dataset(tokenizer, x_valid, y_valid, args.max_len)

        class_weights = make_class_weights(y_train, n_classes=len(le.classes_))
        weights_info = {id2label[i]: float(class_weights[i]) for i in range(len(le.classes_))}
        print("Class weights:", weights_info)

        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=len(le.classes_),
            id2label=id2label,
            label2id=label2id,
        local_files_only=args.local_files_only,
        use_safetensors=args.use_safetensors,
        )
        configure_embedding_trainability(model, args.freeze_embeddings)

        fold_out = os.path.join(args.out_dir, f"fold_{fold}")
        train_args = build_training_arguments(args, fold_out, has_cuda)
        trainer = make_trainer(
            args,
            model,
            ds_train,
            ds_valid,
            data_collator,
            class_weights if should_use_class_weights(args.loss_type) else None,
            train_args,
        )

        trainer.train()
        metrics = trainer.evaluate()
        macro_f1 = float(metrics.get("eval_macro_f1", np.nan))
        fold_scores.append(macro_f1)

        predictions = trainer.predict(ds_valid)
        pred_labels = np.argmax(predictions.predictions, axis=1)
        oof_true.extend(y_valid.tolist())
        oof_pred.extend(pred_labels.tolist())

        fold_metrics.append(
            {
                "fold": fold,
                "macro_f1": macro_f1,
                "n_train_rows": int(len(x_train)),
                "n_valid_rows": int(len(x_valid)),
                "class_weights": weights_info,
                "best_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
            }
        )

        print(f"Fold {fold} eval_macro_f1={macro_f1:.4f}")

    summary = {
        "experiment_name": args.experiment_name,
        "model_name": args.model_name,
        "weighted_loss": args.weighted_loss,
        "loss_type": args.loss_type,
        "focal_gamma": args.focal_gamma,
        "label_smoothing": args.label_smoothing,
        "freeze_embeddings": args.freeze_embeddings,
        "disable_fp16": args.disable_fp16,
        "use_safetensors": args.use_safetensors,
        "use_pseudo": args.use_pseudo,
        "normalize_text": args.normalize_text,
        "n_splits": args.n_splits,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "train_batch": args.train_batch,
        "eval_batch": args.eval_batch,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "patience": args.patience,
        "filter_iphone_only": args.filter_iphone_only,
        "rows": int(len(df)),
        "class_distribution": df[LABEL_COL].value_counts().to_dict(),
        "label_mapping": label2id,
        "fold_scores": fold_scores,
        "mean_macro_f1": float(np.nanmean(fold_scores)),
        "std_macro_f1": float(np.nanstd(fold_scores)),
        "fold_metrics": fold_metrics,
        "confusion_matrix": confusion_matrix(oof_true, oof_pred).tolist(),
        "classification_report": classification_report(
            oof_true,
            oof_pred,
            target_names=[id2label[i] for i in range(len(id2label))],
            output_dict=True,
            zero_division=0,
        ),
    }

    if args.train_final_model:
        full_texts = list(texts)
        full_labels = np.array(y, copy=True)
        if pseudo is not None:
            full_texts.extend(pseudo[TEXT_COL].tolist())
            full_labels = np.concatenate([full_labels, le.transform(pseudo["pseudo_label"].values)])
        summary["final_model_dir"] = train_full_model(args, tokenizer, label2id, id2label, full_texts, full_labels)

    summary_path = Path(args.out_dir) / "experiment_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n=== DL SPRINT SUMMARY ===")
    print("Fold scores:", [round(score, 4) for score in fold_scores])
    print("Mean macroF1:", float(np.nanmean(fold_scores)))
    print("Summary JSON:", summary_path)


if __name__ == "__main__":
    main()









