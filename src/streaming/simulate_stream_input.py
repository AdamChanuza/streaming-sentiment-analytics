import argparse
import csv
import json
import time
from tempfile import NamedTemporaryFile
from pathlib import Path


SUPPORTED_INPUT_EXTENSIONS = {'.json', '.jsonl', '.csv'}


def parse_args():
    parser = argparse.ArgumentParser(description='Simulate file-based streaming input by writing small JSON chunks.')
    parser.add_argument('--input-file', required=True, help='Input JSONL/JSON or CSV file with comments.')
    parser.add_argument('--output-dir', required=True, help='Directory watched by the streaming job.')
    parser.add_argument('--chunk-size', type=int, default=25, help='How many records to write per file.')
    parser.add_argument('--sleep-sec', type=float, default=0.0, help='How long to wait between chunks.')
    parser.add_argument('--max-records', type=int, default=None, help='Optional hard limit on the number of records to emit.')
    parser.add_argument('--format', choices=['json'], default='json', help='Output format for each emitted chunk.')
    return parser.parse_args()


def read_input_records(input_file: str, max_records: int | None = None) -> list[dict]:
    path = Path(input_file)
    if not path.exists():
        raise FileNotFoundError(f'Missing input file: {input_file}')
    if path.suffix.lower() not in SUPPORTED_INPUT_EXTENSIONS:
        raise ValueError(f'Unsupported input format: {path.suffix}. Use JSONL, JSON or CSV.')

    records = []
    if path.suffix.lower() == '.csv':
        with open(path, 'r', encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                records.append(dict(row))
                if max_records is not None and len(records) >= max_records:
                    break
    else:
        with open(path, 'r', encoding='utf-8-sig') as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
                if max_records is not None and len(records) >= max_records:
                    break

    if not records:
        raise ValueError('Input file does not contain any readable records.')
    return records


def determine_start_index(output_dir: Path) -> int:
    existing = sorted(output_dir.glob('batch_*.json'))
    if not existing:
        return 1
    last_name = existing[-1].stem.split('_')[-1]
    try:
        return int(last_name) + 1
    except ValueError:
        return len(existing) + 1


def chunk_records(records: list[dict], chunk_size: int):
    for start in range(0, len(records), chunk_size):
        yield records[start:start + chunk_size]


def write_json_chunk(output_path: Path, rows: list[dict]) -> None:
    # Spark ignores hidden inputs; reveal the completed file with a same-directory rename.
    handle = NamedTemporaryFile('w', encoding='utf-8', dir=output_path.parent,
                                prefix='.', suffix='.tmp', delete=False)
    temporary_path = Path(handle.name)
    try:
        with handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)



def simulate_stream_input(
    input_file: str,
    output_dir: str,
    chunk_size: int,
    sleep_sec: float = 0.0,
    max_records: int | None = None,
) -> list[str]:
    if chunk_size < 1:
        raise ValueError('--chunk-size must be >= 1.')
    if max_records is not None and max_records < 1:
        raise ValueError('--max-records must be >= 1 when provided.')

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    records = read_input_records(input_file=input_file, max_records=max_records)
    start_index = determine_start_index(target_dir)

    written_files = []
    for offset, rows in enumerate(chunk_records(records, chunk_size), start=0):
        file_index = start_index + offset
        output_path = target_dir / f'batch_{file_index:05d}.json'
        write_json_chunk(output_path, rows)
        written_files.append(str(output_path))
        print(f'[OK] Wrote {len(rows)} record(s) to {output_path}')
        if sleep_sec > 0 and file_index != start_index + ((len(records) - 1) // chunk_size):
            time.sleep(sleep_sec)

    return written_files


def main():
    args = parse_args()
    written_files = simulate_stream_input(
        input_file=args.input_file,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        sleep_sec=args.sleep_sec,
        max_records=args.max_records,
    )
    print(f'[INFO] Emitted files: {len(written_files)}')


if __name__ == '__main__':
    main()
