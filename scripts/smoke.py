"""Check the model-backed synthetic demonstration from input through restart."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["negative", "neutral", "positive"]
PROBABILITIES = [f"prob_{label}" for label in LABELS]


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def command(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, check=True)


def parquet_frame(directory):
    paths = sorted(directory.rglob("part-*.parquet"))
    check(bool(paths), f"No saved Parquet files in {directory}")
    frames = []
    for path in paths:
        local_name = str(path.resolve())
        if os.name == "nt" and len(local_name) >= 248:
            local_name = "//?/" + local_name.replace(chr(92), "/")
            local_name = local_name.replace("/", chr(92))
        with open(local_name, "rb") as file:
            frame = pq.ParquetFile(file).read().to_pandas()
        if path.parent.name.startswith("event_date="):
            frame["event_date"] = path.parent.name.split("=", 1)[1]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def check_predictions(frame, expected):
    indexed = frame.set_index("comment_id", verify_integrity=True).sort_index()
    check(list(indexed.index) == sorted(expected), "Input and output identifiers differ.")
    check(indexed["event_date"].to_dict() == expected, "Prediction event dates differ from input dates.")
    probabilities = indexed[PROBABILITIES].astype(float)
    check(probabilities.apply(lambda col: col.between(0.0, 1.0)).all().all(), "Invalid class probabilities.")
    check(((probabilities.sum(axis=1)-1).abs() < 1e-5).all(), "Class probabilities must sum to 1.")
    maxima = probabilities.max(axis=1)
    check(((indexed["confidence"].astype(float)-maxima).abs() < 1e-5).all(), "Confidence differs from the maximum.")
    selected = [probabilities.at[key, f"prob_{label}"] if label in LABELS else -1
                for key, label in indexed["predicted_label"].items()]
    check(all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(selected, maxima)), "A label is not a class with maximal probability.")
    return indexed


def check_daily(frame, predictions):
    totals = predictions.groupby("event_date").size().sort_index()
    reported = frame.groupby("event_date")["n_comments"].sum().sort_index()
    check(totals.to_dict() == reported.to_dict(), "Daily totals disagree with predictions.")
    expected = predictions.groupby(["event_date", "predicted_label"]).size().unstack(fill_value=0)
    expected = expected.reindex(columns=LABELS, fill_value=0)
    daily = frame.set_index("event_date", verify_integrity=True).sort_index()
    columns = [f"{label}_count" for label in LABELS]
    check(daily[columns].to_numpy().tolist() == expected.to_numpy().tolist(), "Daily class counts disagree with predictions.")


def committed_batches(path):
    return {entry.name for entry in path.iterdir() if entry.name.isdecimal()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-only", action="store_true", help="Skip Spark and the restart check.")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYSPARK_SUBMIT_ARGS", "--conf spark.ui.enabled=false --conf spark.sql.shuffle.partitions=2 pyspark-shell")
    output_root = ROOT / "outputs/runtime"
    output_root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="smoke-", dir=output_root))
    input_file = workspace / "prepared.jsonl"
    command("src/preprocessing/prepare_comments.py", "--input", ROOT/"examples/comments.jsonl", "--output", input_file)
    rows = [json.loads(line) for line in input_file.read_text(encoding="utf-8").splitlines()]
    expected = {row["comment_id"]: row["published_at"][:10] for row in rows}
    command("src/pipeline/run_amanda_batch.py", "--input", input_file, "--predictions-output", workspace/"amanda.csv",
            "--daily-output", workspace/"amanda_daily.csv")
    command("src/pipeline/run_dl_batch.py", "--input", input_file, "--predictions-output", workspace/"dl.csv",
            "--daily-output", workspace/"dl_daily.csv", "--device", "cpu", "--local-files-only")
    batches = {}
    for model in ["amanda", "dl"]:
        batches[model] = check_predictions(pd.read_csv(workspace/f"{model}.csv"), expected)
        check_daily(pd.read_csv(workspace/f"{model}_daily.csv"), batches[model])
    command("src/reporting/generate_daily_sentiment_report.py", "--start-date", min(expected.values()),
            "--end-date", max(expected.values()), "--input", input_file, "--amanda-agg", workspace/"amanda_daily.csv",
            "--dl-agg", workspace/"dl_daily.csv", "--output", workspace/"report.html")
    print(f"PASS batch: {len(expected)} predictions and {len(set(expected.values()))} daily rows per model", flush=True)
    if not args.batch_only:
        replay = workspace/"replay"
        command("src/streaming/simulate_stream_input.py", "--input-file", input_file, "--output-dir", replay, "--chunk-size", 4)
        metrics = workspace/"metrics.csv"
        output = workspace/"stream"
        checkpoint = workspace/"checkpoints"
        options = ["--model", "both", "--input-dir", replay, "--output-dir", output,
                   "--checkpoint-dir", checkpoint, "--metrics-path", metrics, "--run-id", "synthetic-smoke",
                   "--available-now", "--master", "local[1]", "--num-partitions", 1, "--device", "cpu"]
        command("src/streaming/run_streaming_pipeline.py", *options)
        before = pd.read_csv(metrics)
        check(len(before) == 4 and before["output_records"].tolist() == [4]*4, "Expected two scoring batches per model.")
        for model in ["amanda", "dl"]:
            current = check_predictions(parquet_frame(output/model/"predictions"), expected)
            check(current["predicted_label"].equals(batches[model]["predicted_label"]), f"Batch/stream labels differ for {model}.")
            check_daily(parquet_frame(output/model/"daily"), current)
            csv_paths = list((output/model/"daily_csv").glob("part-*.csv"))
            check(len(csv_paths)==1, f"Expected a materialized daily CSV for {model}.")
            check_daily(pd.read_csv(csv_paths[0]), current)
            check(committed_batches(checkpoint/model/"predictions"/"commits") == {"0", "1"}, "Scoring checkpoints were not committed.")
            check(bool(committed_batches(checkpoint/model/"daily"/"commits")), "Daily checkpoints were not committed.")
        command("src/streaming/run_streaming_pipeline.py", *options)
        check(pd.read_csv(metrics).equals(before), "Restart unexpectedly processed another scoring batch.")
        for model in ["amanda", "dl"]:
            check_predictions(parquet_frame(output/model/"predictions"), expected)
        print(f"PASS Spark: {len(expected)} unique predictions per model, matching labels and aggregates; no duplicate rows after restart", flush=True)
    print(f"Artifacts: {workspace.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
