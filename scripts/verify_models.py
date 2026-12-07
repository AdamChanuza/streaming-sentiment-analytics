"""Check the unreleased reference artifacts against their recorded SHA-256 digests."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    expected_files = json.loads((root / "configs/reference_artifacts.json").read_text(encoding="utf-8"))
    problems = []
    for artifact in expected_files:
        path = root / ".local/models" / artifact["path"]
        if not path.is_file() or path.stat().st_size != artifact["bytes"]:
            problems.append(f"Missing file or different size: {artifact['path']}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != artifact["sha256"]:
            problems.append(f"Different content: {artifact['path']}")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Verified {len(expected_files)} reference artifacts.")


if __name__ == "__main__":
    main()
