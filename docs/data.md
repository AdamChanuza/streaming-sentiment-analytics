# Data pipeline

The thesis corpus was built with YouTube Data API v3 using English-language search queries about the iPhone 17. Its main retained raw file has 3,004 rows, 2,973 distinct texts and 58 videos. Comment IDs were used for deduplication. Relevance language is a search preference and the data has no comment-level language labels. The collector uses replies included in comment threads and applies configured caps. [YouTube comment implementation](https://developers.google.com/youtube/data/guides/implementation/comments)

The 1,444 annotated rows contain relevance and sentiment labels. Filtering by iPhone relevance and the three valid labels leaves 881 examples, including 295 IDs from the additional hybrid annotation batch outside the main raw file. Annotation used random, topic-targeted and uncertainty samples. AmandaML adds 848 pre-generated pseudo-labels inside training folds. Historical IDs and text need permitted local copies for reproduction.

## Offline demonstration

```powershell
python src/preprocessing/prepare_comments.py --input examples/comments.jsonl --output outputs/runtime/prepared.jsonl
.\scripts\run_batch.ps1 -InputPath outputs/runtime/prepared.jsonl -Device cpu
.\scripts\run_daily_refresh.ps1 -InputPath examples/comments.jsonl -Device cpu -NoOpenReport
```

Use a new name for each normalized export. A minimal input record is shown in [the synthetic fixture](../examples/comments.jsonl). To reproduce the gold feature assembly, put `gold_v5_annotation.csv` in `.local/data/annotated/` and `comment_metadata.csv` in `.local/data/intermediate/`. Run `src/preprocessing/merge_gold_with_comment_metadata.py` and then `src/feature_engineering/build_meta_features.py`, from the repository root.

## Authorized acquisition

`src/data_collection/fetch_daily_comments.py` and `yt_search_and_fetch_comments.py` implement date-window and search-driven acquisition. Review the current [YouTube API policies](https://developers.google.com/youtube/terms/developer-policies) before collecting, storing or deriving data. Provide `YOUTUBE_API_KEY` through the process environment or a local `.env` and keep any result under `.local/data/`. Daily ingestion supports `--start-date`, `--end-date` and `--output`. Run each collector with `--help` for field and cap settings. The live API was outside the final validation.
