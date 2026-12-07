import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.preprocessing.prepare_comments import prepare
from src.streaming.simulate_stream_input import simulate_stream_input, write_json_chunk
from src.utils.prediction_contracts import attach_unified_prediction_columns, build_daily_aggregation_frame


class PipelineContractTest(unittest.TestCase):
    def test_preparation_preserves_punctuation_and_deduplicates_ids(self):
        with TemporaryDirectory() as output:
            root = Path(output)
            source, destination = root/"input.jsonl", root/"output.jsonl"
            rows = [
                {"comment_id": " one ", "text": "Good  display!\nVery readable."},
                {"comment_id": "one", "text": "Duplicate identifier here."},
                {"comment_id": "two", "text": "Fine."},
                {"comment_id": "three", "text": "Works well today."},
            ]
            source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(prepare(source, destination), 2)
            prepared = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["comment_id"] for row in prepared], ["one", "three"])
            self.assertEqual(prepared[0]["text"], "Good display! Very readable.")
            with self.assertRaises(FileExistsError):
                prepare(source, destination)

    def test_replay_emits_only_complete_numbered_files(self):
        with TemporaryDirectory() as output:
            root = Path(output)
            source, replay = root/"input.jsonl", root/"replay"
            rows = [{"comment_id": str(index)} for index in range(3)]
            source.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            paths = [Path(name) for name in simulate_stream_input(str(source), str(replay), 2)]
            self.assertEqual([path.name for path in paths], ["batch_00001.json", "batch_00002.json"])
            self.assertEqual([json.loads(line) for path in paths for line in path.read_text().splitlines()], rows)
            self.assertEqual(sorted(replay.iterdir()), paths)
            failed = replay/"batch_00003.json"
            with self.assertRaises(TypeError):
                write_json_chunk(failed, [{"unserializable": object()}])
            self.assertEqual(sorted(replay.iterdir()), paths)
            with self.assertRaises(ValueError):
                simulate_stream_input(str(source), str(replay), 2, max_records=0)

    def test_contract_uses_event_time_and_preserves_class_counts(self):
        data = pd.DataFrame({
            "published_at": ["2025-11-02T18:00:00Z", None],
            "ingested_at": ["2025-11-03T18:00:00Z", "2025-11-02T19:00:00Z"],
            "amanda_pred": ["positive", "negative"],
            "amanda_prob_negative": [.1, .7],
            "amanda_prob_neutral": [.2, .2],
            "amanda_prob_positive": [.7, .1],
        })
        predictions = attach_unified_prediction_columns(data, model_key="amanda", processing_mode="batch", run_id="contract-test")
        self.assertEqual(predictions["event_date"].tolist(), ["2025-11-02", "2025-11-02"])
        self.assertEqual(predictions["confidence"].tolist(), [.7, .7])
        daily = build_daily_aggregation_frame(predictions, model_key="amanda", processing_mode="batch")
        self.assertEqual(daily["n_comments"].tolist(), [2])
        self.assertEqual(daily["negative_count"].tolist(), [1])
        self.assertEqual(daily["positive_count"].tolist(), [1])


if __name__ == "__main__":
    unittest.main()

