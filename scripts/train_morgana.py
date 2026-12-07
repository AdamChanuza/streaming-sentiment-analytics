"""Run the recorded MorganaDL configuration on a permitted local annotated set."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", help="Override the model ID with a local upstream snapshot.")
    parser.add_argument("--cv-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    settings = json.loads((root / "configs/morgana.json").read_text(encoding="utf-8"))
    if args.base_model:
        settings["model_name"] = args.base_model
    command = [sys.executable, str(root / "src/dl/final_model/train_dl_comparison_roberta.py")]
    for name, value in settings.items():
        flag = "--" + name.replace("_", "-")
        command.append(flag)
        if value is not True:
            command.append(str(value))
    command += ["--data-path", str(args.data.resolve()), "--out-dir", str(args.output_dir.resolve())]
    command += ["--experiment-name", "morgana_weighted_ce_ls005"]
    if not args.cv_only:
        command.append("--train-final-model")
    if args.offline:
        command.append("--local-files-only")
    subprocess.run(command, cwd=root, check=True)


if __name__ == "__main__":
    main()
