"""
Ablation experiment script.

Runs 7 variants of OSVO on a specified dataset to produce Table 2.

Variants
--------
1. osvo_full         full OSVO (baseline)
2. no_subject        global subject (disable subject-conditioning)
3. no_orc            teacher-forced pairs (no rollout)
4. no_grouped_norm   flat aggregation (no per-question normalisation)
5. no_rollback       always accept updates (no validation check)
6. one_shot          build vectors once from all data (≈ ORBIT)
7. no_accept         alias for no_rollback

Usage
-----
python scripts/run_ablation.py \
    --model /path/to/Qwen3-8B \
    --dataset gsm8k \
    --max_train 150 \
    --output_dir ./ablation_results
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

_OSVO_ROOT = Path(__file__).resolve().parents[2]
if str(_OSVO_ROOT) not in sys.path:
    sys.path.insert(0, str(_OSVO_ROOT))

import OSVO.compat as _compat  # noqa: F401

from OSVO.compat import (
    RolloutConfig, InterventionConfig, ExperimentConfig,
    LayerScope, ModelWrapper, DatasetLoader,
)
from OSVO.config import OSVOConfig
from OSVO.online_trainer import OnlineTrainer
from OSVO.evaluate import run_experiment, evaluate_vanilla
from OSVO.utils.reward_fns import get_score_fn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("run_ablation")


# --------------------------------------------------------------------------- #
# Ablation variant definitions
# --------------------------------------------------------------------------- #

ABLATION_VARIANTS = {
    "osvo_full": {
        "desc": "Full OSVO (all components enabled)",
    },
    "no_subject": {
        "desc": "Global subject (disable subject-conditioning)",
        "use_global_subject": True,
    },
    "no_orc": {
        "desc": "Teacher-forced pairs (no rollout)",
        "use_teacher_forced_pairs": True,
    },
    "no_grouped_norm": {
        "desc": "Flat aggregation (no per-question normalisation)",
        "use_grouped_normalization": False,
    },
    "no_rollback": {
        "desc": "Always accept (no validation rollback)",
        "accept_if_improves": False,
    },
    "one_shot": {
        "desc": "Build vectors once (≈ ORBIT, no incremental updates)",
        "use_one_shot": True,
    },
}


# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--dataset", type=str, default="gsm8k")
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--max_train", type=int, default=150)
    p.add_argument("--max_test", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--variants", type=str, nargs="+",
                   default=list(ABLATION_VARIANTS.keys()),
                   help="Subset of variant names to run")
    # Defaults matching run_osvo.py
    p.add_argument("--num_rollouts", type=int, default=8)
    p.add_argument("--rollout_temp", type=float, default=0.8)
    p.add_argument("--max_rollout_tokens", type=int, default=16)
    p.add_argument("--reread_weight", type=float, default=0.5)
    p.add_argument("--format_type", type=str, default="generation")
    p.add_argument("--layer_scope", type=str, default="first_n")
    p.add_argument("--num_layers", type=int, default=5)
    p.add_argument("--scaling", type=str, default="max_norm")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--components", type=str, default="mlp_act,attn_out")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--classifier_url", type=str, default="http://localhost:8001/v1")
    p.add_argument("--classifier_model", type=str, default="Qwen3-8B")
    p.add_argument("--bge_url", type=str, default="http://localhost:10013/v1")
    p.add_argument("--bge_model", type=str, default="bge-m3")
    p.add_argument("--output_dir", type=str, default="./ablation_results")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    args = parse_args()

    scope_map = {"all": LayerScope.ALL, "first_n": LayerScope.FIRST_N,
                 "last_n": LayerScope.LAST_N}

    base_rollout = RolloutConfig(
        num_rollouts=args.num_rollouts,
        temperature=args.rollout_temp,
        max_rollout_tokens=args.max_rollout_tokens,
        use_reread_fallback=True,
        format_type=args.format_type,
    )
    base_rollout.reread_weight = args.reread_weight

    base_intervention = InterventionConfig(
        layer_scope=scope_map[args.layer_scope],
        num_layers=args.num_layers,
        scaling_method=args.scaling,
        intervention_strength=args.strength,
        components=args.components.split(","),
        prefill_only=True,
        use_grouped_normalization=True,
    )

    base_osvo = OSVOConfig(
        batch_size=args.batch_size,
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
        rollout=base_rollout,
        intervention=base_intervention,
        seed=args.seed,
    )

    logger.info("Loading model: %s", args.model)
    model = ModelWrapper(exp_cfg)

    loader = DatasetLoader(data_root=args.data_root, model_name=args.model)
    train_data, test_data = loader.load(
        args.dataset,
        max_train=args.max_train,
        max_test=args.max_test,
    )
    score_fn = get_score_fn(args.dataset)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {}

    for variant_name in args.variants:
        if variant_name not in ABLATION_VARIANTS:
            logger.warning("Unknown variant: %s — skipping", variant_name)
            continue

        spec = ABLATION_VARIANTS[variant_name]
        logger.info("\n--- Ablation variant: %s ---", variant_name)
        logger.info("  %s", spec["desc"])

        # Build modified configs for this variant
        osvo_cfg = copy.deepcopy(base_osvo)
        intervention_cfg = copy.deepcopy(base_intervention)

        for key, val in spec.items():
            if key == "desc":
                continue
            if hasattr(osvo_cfg, key):
                setattr(osvo_cfg, key, val)
            elif hasattr(intervention_cfg, key):
                setattr(intervention_cfg, key, val)

        trainer = OnlineTrainer(
            model=model,
            rollout_config=base_rollout,
            intervention_config=intervention_cfg,
            osvo_config=osvo_cfg,
        )

        result = run_experiment(
            trainer=trainer,
            train_data=train_data,
            test_data=test_data,
            score_fn=score_fn,
            dataset_name=args.dataset,
            max_new_tokens=args.max_new_tokens,
            max_train_samples=args.max_train,
            max_test_samples=args.max_test,
        )

        summary[variant_name] = {
            "desc": spec["desc"],
            "vanilla_accuracy": result.vanilla.accuracy,
            "osvo_accuracy": result.osvo.accuracy,
            "delta": result.osvo.accuracy - result.vanilla.accuracy,
        }

        logger.info(
            "%s: vanilla=%.4f  osvo=%.4f  delta=%+.4f",
            variant_name,
            result.vanilla.accuracy,
            result.osvo.accuracy,
            result.osvo.accuracy - result.vanilla.accuracy,
        )

    # Print ablation table
    logger.info("\n=== ABLATION TABLE (%s) ===", args.dataset)
    logger.info("%-25s  %8s  %8s  %8s", "variant", "vanilla", "osvo", "delta")
    for name, r in summary.items():
        logger.info("%-25s  %8.4f  %8.4f  %+8.4f",
                    name, r["vanilla_accuracy"], r["osvo_accuracy"], r["delta"])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"ablation_{args.dataset}_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({"dataset": args.dataset, "results": summary}, f, indent=2)
    logger.info("Saved ablation results to %s", out_path)


if __name__ == "__main__":
    main()
