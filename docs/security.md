# Local credentials and release hygiene

The metadata and acquisition commands read `YOUTUBE_API_KEY` from the process environment or from an ignored local `.env` file. [The example environment file](../.env.example) contains an empty setting. Synthetic replay requires no API credentials.

Keep model artifacts, acquired data and runtime outputs under the ignored `.local/` and `outputs/` directories. Runtime files can contain local paths, input identifiers and raw text. Review what Git will include before creating a commit. Load AmandaML joblib components only from trusted sources and validate reference files with `scripts/verify_models.py`.

Check data and weight distribution rights before uploading release assets. [Sources and distribution terms](../THIRD_PARTY_NOTICES.md)

