# Streaming Sentiment Analytics

Classify product comments with **AmandaML** and **MorganaDL** in batch or with Apache Spark Structured Streaming. The project accompanies Adam Konrad Chanuza’s master’s research on how a classical NLP ensemble and a fine-tuned Transformer compare on the same three-class sentiment task.

[Quick start](#quick-start) · [Synthetic demo](#synthetic-demo) · [Research results](#research-results) · [Streaming](docs/streaming.md) · [Model artifacts](docs/setup.md#model-artifacts)

## Architecture

```mermaid
flowchart LR
    INPUT["Local comments (JSONL)"] --> PREP["Normalize and validate"]
    PREP --> BATCH["Pandas batch"]
    PREP --> REPLAY["Replay files"]
    REPLAY --> SPARK["Spark micro-batches"]
    BATCH --> SCORE["AmandaML or MorganaDL"]
    SPARK --> SCORE
    SCORE --> FORMAT["Shared prediction schema"]
    FORMAT --> STORED["CSV or partitioned Parquet"]
    STORED --> DAILY["Daily sentiment aggregates"]
    DAILY --> REPORT["HTML report"]
```

[Architecture and data contract](docs/architecture.md) · [Data pipeline and acquisition](docs/data.md)

**AmandaML** stacks character TF-IDF/SVD, VADER and NRC features, supervised fastText and CatBoost. A logistic regression meta-model combines the aligned class probabilities.

**MorganaDL** fine-tunes CardiffNLP’s Twitter RoBERTa with weighted cross-entropy and label smoothing. Both models predict negative, neutral or positive sentiment using the same output schema. [Training and evaluation](docs/models.md)

## Synthetic demo

Eight original synthetic comments were scored by both reference models. These three rows are from the verified CPU batch run. The same labels were observed in the Spark run for each model and comment ID. The examples carry no evaluation labels.

| Synthetic comment | AmandaML | MorganaDL |
| --- | --- | --- |
| The brighter screen is easy to read on my train ride. | Positive · 0.7576 | Neutral · 0.6233 |
| Does the base model accept a second eSIM? | Neutral · 0.6720 | Neutral · 0.9620 |
| The store lists the blue version with 256 GB of storage. | Negative · 0.6119 | Neutral · 0.9648 |

[All 16 predictions](examples/batch-predictions.csv) · [Daily totals](examples/daily-aggregates.csv) · [Downloadable HTML report](examples/daily-report.html)

![Daily HTML report for eight synthetic comments, showing AmandaML and MorganaDL sentiment distributions](examples/daily-report.png)

### Spark Structured Streaming

The bounded file replay processed two micro-batches of four comments per model. The observed outputs contained eight unique predictions per model and two daily aggregate rows per model. The checkpoint restart produced no additional scoring batches.

| Model | Execution | Micro-batches | Input | Predictions | Additional batches after restart |
| --- | --- | ---: | ---: | ---: | ---: |
| AmandaML | Spark workers via `mapInPandas` | 2 | 8 | 8 | 0 |
| MorganaDL | Spark driver via `driver_safe` | 2 | 8 | 8 | 0 |

[Scoring batches](examples/streaming-batches.csv) · [Streaming diagram and checkpoint behavior](docs/streaming.md) · [Validation record](docs/validation.md)

## Research results

The annotated evaluation subset contains 881 records. AmandaML used nested five-fold cross-validation. MorganaDL used stratified three-fold cross-validation. The split protocols differ, and the evaluation covers one topic.

| Configuration | Macro-F1 | Evidence |
| --- | ---: | --- |
| AmandaML EXP20 | 0.6876 | Pooled result from the archived reevaluation matrix |
| MorganaDL E11 | 0.7052 | Mean across three saved research folds |
| MorganaDL deployment rerun | 0.7001 | Mean across three saved folds for the deployment configuration |

![Reported macro-F1 and per-class pooled F1](results/figures/model-comparison.png)

![Confusion matrices for AmandaML EXP20, MorganaDL E11 and the MorganaDL deployment rerun](results/figures/confusion-matrices.png)

The historical word and character TF-IDF baselines were independently reproduced at 0.6075 and 0.6147 during the thesis audit. [Methods, provenance and detailed results](results/README.md)

## Quick start

### Without private model artifacts

Inspect the saved demo outputs above, normalize the synthetic input, verify the prediction contract and regenerate the research plots from the archived aggregate evidence. These steps require no Java, model weights, YouTube credentials or PyTorch installation.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install pandas==2.3.3
python -m unittest discover -s tests -v
python src/preprocessing/prepare_comments.py --input examples/comments.jsonl --output outputs/runtime/prepared.jsonl
```

Use a new output filename when repeating the normalization command. For the plots, install [requirements-figures.txt](requirements-figures.txt) and run `python scripts/plot_results.py`.

### With authorized trained artifacts

For the batch or Spark demo, install the full runtime and PyTorch using the [setup guide](docs/setup.md). Place the authorized AmandaML components and MorganaDL weights and tokenizer under the model directories documented in that guide. The reference weights are private. The CardiffNLP upstream download provides a starting point for training and does not contain the thesis checkpoint.

```powershell
.\scripts\run_batch.ps1 -Device cpu
python scripts/smoke.py --batch-only
```

With JDK 17 and a compatible Spark environment, `python scripts/smoke.py` also runs the bounded Spark replay and checkpoint test. For a manually controlled run, see the [streaming guide](docs/streaming.md). Use `driver_safe` for MorganaDL on the validated Windows stack. The current `partitioned` implementation is experimental and exits with a Python worker error on that stack.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Acquisition, preprocessing, training, inference, aggregation and reporting |
| `scripts/` | Batch, replay, streaming, smoke tests and plot generation |
| `configs/` | DL training preset and reference artifact fingerprints |
| `examples/` | Synthetic inputs, saved predictions, stream summaries and HTML preview |
| `results/` | Recorded aggregate research evidence and reproducible plots |
| `tests/` | Contract and replay checks |
| `docs/` | Setup, model recipes, architecture and validation |

## Limitations and licensing

The validated deployment uses local file replay. It does not establish performance on a multi-node cluster. `driver_safe` collects each micro-batch in memory. An orderly restart was verified, while a crash after a successful append can cause a batch to be written again. [Streaming limitations](docs/streaming.md)

The original comments and private weights stay outside Git. Obtain authorization for training inputs and model artifacts before using the research recipe. The [third-party notices](THIRD_PARTY_NOTICES.md) describe the upstream CardiffNLP and NRC terms and the conditions relevant to the YouTube study.

