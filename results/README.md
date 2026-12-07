# Verified experimental results

## Final configurations

| Model | Accuracy | Macro precision | Macro recall | Reported macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| AmandaML EXP20 reevaluation | 0.6913 | 0.6877 | 0.6875 | 0.6876 |
| MorganaDL E11 research | 0.7140 | 0.7068 | 0.7066 | 0.7052 |
| MorganaDL deployment rerun | 0.7094 | 0.7028 | 0.7019 | 0.7001 |

Accuracy, precision and recall in this table are pooled from the confusion counts for each model. AmandaML's reported macro-F1 is also pooled from the archived reevaluation. MorganaDL's two reported values are means across the stored validation folds. Its pooled macro-F1 values are 0.70509567 (E11) and 0.70021396 (deployment rerun). A score for the deployment configuration describes its cross-validation run. Final weights were fitted separately on the full training data.

![Three confusion matrices with counts and within-class percentages](figures/confusion-matrices.png)

The class-level advantage for E11 was largest for positive comments (F1 0.7945 vs. 0.7403 for AmandaML). Both approaches scored close to 0.60 for neutral. The class counts in all matrices are 306 negative, 264 neutral and 311 positive. The experiment is comparative evidence under two validation protocols. It did not estimate a paired confidence interval.

## Provenance and reproduction

- `verified_results.json` records aggregate confusion counts and archived fold scores. For AmandaML the source was the 881-record reevaluation matrix `III6_confusion_matrix_AmandaML_clean.csv` and the accompanying `Amanda_reewaluacja_metryk_summary.json`. For DL the sources were the E11 and deployment summary JSONs.
- `historical_experiments.csv` records verified stage metrics. The audit repeated the two TF-IDF baseline configurations and obtained 0.60750351 (word) and 0.61465268 (character). Other stage scores were verified in stored summaries. The 0.6879 AmandaML score in earlier metadata has separate provenance and was excluded from the final table.
- `historical_local_benchmark.csv` records one small, archived run per model. The replay used 20 records in four micro-batches. AmandaML wrote all 20 in 45.4439 seconds wall time and MorganaDL wrote all 20 in 37.4002 seconds. Those elapsed times encompass startup. The run is a local functional and timing check rather than a throughput estimate.
- Portfolio smoke tests use eight synthetic comments with no gold labels. They verify the processing path and checkpoint behavior. The [validation notes](../docs/validation.md) specify what ran.

Regenerate both plots and the derived metrics CSV with `python -m pip install -r requirements-figures.txt` followed by `python scripts/plot_results.py`. The plot script validates reported values against the confusion counts or fold average as appropriate.
