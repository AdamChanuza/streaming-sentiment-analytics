# Synthetic demonstration

The eight comments in `comments.jsonl` were written to exercise the pipeline. Their identifiers, timestamps and like counts are synthetic. They have no reference labels.

| File | Source |
| --- | --- |
| [Batch predictions](batch-predictions.csv) | Eight saved CPU batch predictions per reference model. Includes the selected label and three probabilities. |
| [Streaming batches](streaming-batches.csv) | Scoring counters from the bounded Spark replay and checkpoint check. |
| [Daily aggregates](daily-aggregates.csv) | Per-model daily counts from the same run’s batch outputs. The Spark smoke checks the aggregate counts and prediction labels against the batch results. |
| [Daily HTML report](daily-report.html) | The generated report with a synthetic-data label. [Screenshot](daily-report.png) |

These files contain selected fields from the actual demonstration run. Confidence values are model scores. The example is a functional check and does not measure classification quality.

