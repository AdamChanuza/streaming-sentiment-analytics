"""Normalize and validate a local input file before batch scoring or replay."""
import argparse
import json
from pathlib import Path


def prepare(source: Path, destination: Path) -> int:
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ.")
    records = []
    seen = set()
    with source.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number}: expected a JSON object.")
            key = row.get("comment_id")
            text = row.get("text")
            if not isinstance(key, str) or not key.strip() or not isinstance(text, str):
                raise ValueError(f"Line {line_number}: expected a nonempty comment_id and a text string.")
            key = key.strip()
            if key in seen:
                continue
            clean_text = " ".join(text.split())
            if len(clean_text.split()) < 3:
                continue
            seen.add(key)
            records.append({**row, "comment_id": key, "text": clean_text})
    if not records:
        raise ValueError("The input contains no comments meeting the minimum length.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Prepared {prepare(args.input, args.output)} records.")


if __name__ == "__main__":
    main()
