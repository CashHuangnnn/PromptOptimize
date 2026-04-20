from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wntext_lab.pipeline import WhyNotTextRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Why Not Text experiments.")
    parser.add_argument("--config", required=True, help="Path to experiment JSON config.")
    args = parser.parse_args()
    runner = WhyNotTextRunner(args.config)
    summary = runner.run()
    print(f"Saved summary to {ROOT / runner.config.get('results_dir', 'results') / 'summary.json'}")
    print(summary["methods"].keys())


if __name__ == "__main__":
    main()
