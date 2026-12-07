# Model pipelines and reproducibility

## AmandaML

EXP20 concatenates three sets of aligned class probabilities for the meta-classifier. The calibrated sklearn branch uses character n-grams (3, 5), TF-IDF, 200 SVD components, VADER, NRC emotion counts and three metadata features. FastText uses supervised softmax with 200 dimensions, 50 epochs, learning rate 0.5 and word bigrams. CatBoost uses MultiClass loss, 800 iterations, depth 6 and learning rate 0.05. Inner gold-only out-of-fold predictions for stacking come from base models trained on the fold's training gold plus fixed pseudo-labels. Outer evaluation uses five stratified folds.

With authorized data placed in `.local/data/processed/`:

```powershell
python src/evaluation/evaluate_amanda.py --output-dir outputs/runtime/amanda-cv
python src/ml/amanda/train_final_amanda_exp20.py --output-dir outputs/runtime/amanda-fit
```

The commands accept `--gold`, `--pseudo` and `--unlabeled`. Relevant fields are `text`, `target`, `sentiment` and the three metadata features for gold, and `text` and `pseudo_label` for pseudo examples. The optional unlabeled data supplies metadata when matching comment IDs and metadata columns exist. After training, place the four artifacts together in the local inference directory described in [setup](setup.md).

## MorganaDL

Both the archived E11 research experiment and the deployment rerun use Twitter RoBERTa, a stratified 3-fold split and the configuration in [morgana.json](../configs/morgana.json). The recipe uses 4 epochs, training and evaluation batches of 8 and 16, gradient accumulation 2, learning rate 1.5e-5, weight decay 0.01, warmup ratio 0.06, patience 2 and a maximum length of 256. Weighted cross-entropy uses label smoothing 0.05. The configuration excludes pseudo-labels. The final-fit option trains over the available gold after CV and writes its tokenizer and weights.

```powershell
python -m pip install -r requirements-training.txt
python scripts/train_morgana.py --data .local/data/annotated/gold_v5_annotation.csv --output-dir outputs/runtime/morgana-fit
```

Use `--cv-only` for evaluation without final weights. Supply a permitted, pinned local upstream snapshot with `--base-model <snapshot-dir> --offline`. The annotated CSV is semicolon-delimited and uses `target`, `text` and `sentiment`. Place a chosen final export in the local MorganaDL inference directory. Keep the source revision, configuration, data provenance and environment with any future export.

## Reproduction scope

An upstream download alone yields CardiffNLP weights. The exact AmandaML and MorganaDL reference artifacts require private access and their recorded hashes. The historical corpus and fixed pseudo-labels are likewise required to repeat the thesis experiment. Training on independently obtained inputs produces a new experiment. Full training was kept outside the portfolio smoke checks.
