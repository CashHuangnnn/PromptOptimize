"""
Main experiment script.

Usage
-----
python scripts/run_osvo.py \
    --model /path/to/Qwen3-8B \
    --dataset gsm8k \
    --batch_size 16 \
    --max_train 150 \
    --max_test 500 \
    --output_dir ./results

Multiple datasets
-----------------
python scripts/run_osvo.py \
    --model /path/to/Qwen3-8B \
    --datasets gsm8k mmlu boolq winogrande \
    --max_train 150
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Allow running as a top-level script
_OSVO_ROOT = Path(__file__).resolve().parents[2]
if str(_OSVO_ROOT) not in sys.path:
    sys.path.insert(0, str(_OSVO_ROOT))

# ORBIT path is set up by compat
import OSVO.compat as _compat  # noqa: F401

from OSVO.compat import (
    RolloutConfig, InterventionConfig, ExperimentConfig,
    LayerScope, ModelWrapper, DatasetLoader,
)
from OSVO.config import OSVOConfig
from OSVO.online_trainer import OnlineTrainer
from OSVO.evaluate import run_experiment
from OSVO.utils.reward_fns import get_score_fn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("run_osvo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OSVO: Online Subject-conditioned Vector Optimisation"
    )
    # Model
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--dtype", type=str, default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    # Dataset(s)
    p.add_argument("--dataset", type=str, default=None,
                   help="Single dataset name (use --datasets for multiple)")
    p.add_argument("--datasets", type=str, nargs="+", default=None)
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--max_train", type=int, default=150)
    p.add_argument("--max_test", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=32)
    # Rollout (ORC)
    p.add_argument("--num_rollouts", type=int, default=8)
    p.add_argument("--rollout_temp", type=float, default=0.8)
    p.add_argument("--max_rollout_tokens", type=int, default=16)
    p.add_argument("--reread_weight", type=float, default=0.5)
    p.add_argument("--format_type", type=str, default="generation",
                   choices=["generation", "chat"])
    # Intervention (CSS)
    p.add_argument("--layer_scope", type=str, default="first_n",
                   choices=["all", "first_n", "last_n"])
    p.add_argument("--num_layers", type=int, default=5)
    p.add_argument("--scaling", type=str, default="max_norm",
                   choices=["max_norm", "l2_norm", "softmax", "none"])
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--components", type=str, default="mlp_act,attn_out")
    p.add_argument("--prefill_only", action="store_true", default=True)
    p.add_argument("--grouped_norm", action="store_true", default=True)
    # OSVO-specific
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--val_split", type=float, default=0.2)
    p.add_argument("--val_sample_size", type=int, default=64)
    p.add_argument("--no_accept_filter", action="store_true")
    p.add_argument("--retrieval_top_k", type=int, default=3)
    p.add_argument("--retrieval_threshold", type=float, default=0.7)
    p.add_argument("--merge_strategy", type=str, default="weighted_avg",
                   choices=["weighted_avg", "replace"])
    # Service URLs
    p.add_argument("--classifier_url", type=str, default="http://localhost:8001/v1")
    p.add_argument("--classifier_model", type=str, default="Qwen3-8B")
    p.add_argument("--bge_url", type=str, default="http://localhost:10013/v1")
    p.add_argument("--bge_model", type=str, default="bge-m3")
    # Output
    p.add_argument("--output_dir", type=str, default="./results")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_configs(args: argparse.Namespace):
    scope_map = {"all": LayerScope.ALL, "first_n": LayerScope.FIRST_N,
                 "last_n": LayerScope.LAST_N}

    rollout_cfg = RolloutConfig(
        num_rollouts=args.num_rollouts,
        temperature=args.rollout_temp,
        max_rollout_tokens=args.max_rollout_tokens,
        use_reread_fallback=True,
        format_type=args.format_type,
    )
    # Attach reread_weight as a dynamic attribute (used by OnlineTrainer)
    rollout_cfg.reread_weight = args.reread_weight

    intervention_cfg = InterventionConfig(
        layer_scope=scope_map[args.layer_scope],
        num_layers=args.num_layers,
        scaling_method=args.scaling,
        intervention_strength=args.strength,
        components=args.components.split(","),
        prefill_only=args.prefill_only,
        use_grouped_normalization=args.grouped_norm,
    )

    osvo_cfg = OSVOConfig(
        batch_size=args.batch_size,
        val_split_ratio=args.val_split,
        val_sample_size=args.val_sample_size,
        accept_if_improves=not args.no_accept_filter,
        retrieval_top_k=args.retrieval_top_k,
        retrieval_threshold=args.retrieval_threshold,
        merge_strategy=args.merge_strategy,
        classifier_base_url=args.classifier_url,
        classifier_model_name=args.classifier_model,
        bge_base_url=args.bge_url,
        bge_model_name=args.bge_model,
        seed=args.seed,
        max_train_samples=args.max_train,
        output_dir=args.output_dir,
    )

    exp_cfg = ExperimentConfig(
        model_name=args.model,
        dtype=args.dtype,
        rollout=rollout_cfg,
        intervention=intervention_cfg,
        seed=args.seed,
    )

    return rollout_cfg, intervention_cfg, osvo_cfg, exp_cfg


def main():
    args = parse_args()

    datasets = args.datasets or ([args.dataset] if args.dataset else ["gsm8k"])

    rollout_cfg, intervention_cfg, osvo_cfg, exp_cfg = build_configs(args)

    logger.info("Loading model: %s", args.model)
    model = ModelWrapper(exp_cfg)

    loader = DatasetLoader(data_root=args.data_root, model_name=args.model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for dataset_name in datasets:
        logger.info("--- Dataset: %s ---", dataset_name)

        train_data, test_data = loader.load(
            dataset_name,
            max_train=args.max_train,
            max_test=args.max_test,
        )

        score_fn = get_score_fn(dataset_name)

        # Fresh trainer per dataset
        trainer = OnlineTrainer(
            model=model,
            rollout_config=rollout_cfg,
            intervention_config=intervention_cfg,
            osvo_config=osvo_cfg,
        )

        result = run_experiment(
            trainer=trainer,
            train_data=train_data,
            test_data=test_data,
            score_fn=score_fn,
            dataset_name=dataset_name,
            max_new_tokens=args.max_new_tokens,
            max_train_samples=args.max_train,
            max_test_samples=args.max_test,
        )

        all_results[dataset_name] = {
            "vanilla_accuracy": result.vanilla.accuracy,
            "osvo_accuracy": result.osvo.accuracy,
            "delta": result.osvo.accuracy - result.vanilla.accuracy,
            "n_train": len(train_data),
            "n_test": result.osvo.total,
        }

        # Save per-dataset detail
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"{dataset_name}_{ts}.json"
        with open(out_path, "w") as f:
            json.dump({
                "config": vars(args),
                "results": all_results[dataset_name],
                "training_log": result.training_log,
            }, f, indent=2)
        logger.info("Saved to %s", out_path)

        # Save vector library
        trainer.library.save(
            str(output_dir / f"{dataset_name}_library_{ts}.jsonl")
        )

    # Summary table
    logger.info("\n=== SUMMARY ===")
    logger.info("%-15s  %8s  %8s  %8s", "dataset", "vanilla", "osvo", "delta")
    for ds, r in all_results.items():
        logger.info("%-15s  %8.4f  %8.4f  %+8.4f",
                    ds, r["vanilla_accuracy"], r["osvo_accuracy"], r["delta"])

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Summary saved to %s", summary_path)


if __name__ == "__main__":
    main()
