import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BATCH_DIR = Path(__file__).resolve().parent
AMANDA = BATCH_DIR / 'run_amanda_batch.py'
DL = BATCH_DIR / 'run_dl_batch.py'


def parse_args():
    parser = argparse.ArgumentParser(description='Unified batch entrypoint for the thesis repository with AmandaML and MorganaDL.')
    parser.add_argument(
        '--model',
        choices=['amanda', 'dl', 'all'],
        default='all',
        help="CLI compatibility values: 'amanda' = AmandaML, 'dl' = MorganaDL.",
    )
    parser.add_argument('--input', default=str(ROOT / 'examples' / 'comments.jsonl'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--skip-aggregate', action='store_true')
    return parser.parse_args()


def run_script(script: Path, extra_args: list[str]):
    cmd = [sys.executable, str(script)] + extra_args
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main():
    args = parse_args()
    shared = ['--input', args.input]
    if args.skip_aggregate:
        shared.append('--skip-aggregate')

    if args.model in ['amanda', 'all']:
        run_script(AMANDA, shared)

    if args.model in ['dl', 'all']:
        dl_args = shared + ['--device', args.device, '--local-files-only']
        run_script(DL, dl_args)


if __name__ == '__main__':
    main()


