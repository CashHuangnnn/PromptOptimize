from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wntext_lab.utils import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Why Not Text results.")
    parser.add_argument("--results-dir", required=True, help="Directory containing result JSON files.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    rows = []
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "summary.json":
            continue
        payload = load_json(path)
        evaluation = payload.get("evaluation", {})
        rows.append((path.stem, evaluation.get("accuracy", 0.0), payload.get("text_memory_size", 0), payload.get("vector_memory_size", 0)))

    print("| method | accuracy | text memory | vector memory |")
    print("|---|---:|---:|---:|")
    for method, accuracy, text_size, vector_size in rows:
        print(f"| {method} | {accuracy:.4f} | {text_size} | {vector_size} |")


if __name__ == "__main__":
    main()
