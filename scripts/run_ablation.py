from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wntext_lab.ablations import build_standard_ablation_methods
from wntext_lab.pipeline import WhyNotTextRunner
from wntext_lab.utils import load_json, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standard ablation suite.")
    parser.add_argument("--config", required=True, help="Path to ablation JSON config.")
    args = parser.parse_args()

    config = load_json(args.config)
    base_methods = config.get("methods", [])
    if len(base_methods) != 1:
        raise ValueError("Ablation config should contain exactly one base method.")
    ablation_methods = build_standard_ablation_methods(base_methods[0])
    run_config = deepcopy(config)
    run_config["methods"] = ablation_methods
    generated_path = ROOT / "configs" / "_generated_ablation_runtime.json"
    save_json(run_config, generated_path)

    runner = WhyNotTextRunner(str(generated_path))
    summary = runner.run()
    print(f"Saved ablation summary to {ROOT / runner.config.get('results_dir', 'results') / 'summary.json'}")
    print(summary["methods"].keys())


if __name__ == "__main__":
    main()
