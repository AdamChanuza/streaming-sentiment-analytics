# Architecture and data contracts

Batch and streaming share model adapters and the prediction contract. Batch uses Pandas and writes individually scored comments and day-level counts to separate CSVs. Streaming uses explicit schemas and writes scored rows as Snappy Parquet partitioned by `event_date`. A separate query reads that Parquet and refreshes aggregation snapshots.

| Stage | Contract |
| --- | --- |
| Source | One JSON record per line for file replay. Supply a stable `comment_id`, a `text` string and an ISO 8601 `published_at` or `ingested_at`. Batch also supports CSV. |
| AmandaML | `text` and optional likes, age and edit signals. A prepared dataset can supply `meta_like_log`, `meta_age_days` and `meta_is_edited`. During raw inference, missing age and edit variables fall back to zero. |
| MorganaDL | A configured text field, `text_clean` or `text`. Three probabilities follow the model configuration's label map. |
| Prediction | `run_id`, `processing_mode`, `model_name`, `model_version`, `event_date`, `comment_id`, `predicted_label`, `confidence` and probabilities in the negative, neutral and positive order. Stream records also include `batch_id` and source metadata. |
| Daily aggregate | Per run, model and UTC date, the comment count, three class counts and corresponding fractions. Day follows the publication timestamp with ingestion time as the fallback. |
| Daily refresh | A PowerShell wrapper can run both batch paths against one local file and render an HTML summary. API fetching is optional and requires a separately configured key and approved use. |

Keep outputs that contain comments, identifiers or file paths in the ignored runtime area. Validate unique identifiers, expected probabilities and aggregate totals when comparing batch and streaming.
