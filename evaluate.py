"""
Unified evaluation interface for OSVO experiments.

Evaluates three conditions in one call:
  - vanilla     : base model, no adaptation
  - orbit       : one global vector built from train_data
  - osvo        : online subject-conditioned vectors

Also measures average system-prompt length over training steps for the
text-based baseline (MNL), enabling the context-length analysis figure.
"""
from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from OSVO.compat import (
    InterventionConfig,
    RolloutConfig,
)
from OSVO.online_trainer import OnlineTrainer, Sample, ScoreFn

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #

@dataclass
class DatasetResult:
    dataset_name: str
    accuracy: float
    total: int
    correct: int
    avg_inference_time_ms: float = 0.0
    predictions: List[Tuple[str, str, bool]] = field(default_factory=list)


@dataclass
class ExperimentResult:
    dataset_name: str
    vanilla: DatasetResult
    osvo: DatasetResult
    training_log: List[Dict] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Core evaluator
# --------------------------------------------------------------------------- #

def evaluate_dataset(
    trainer: OnlineTrainer,
    test_data: List[Sample],
    score_fn: ScoreFn,
    dataset_name: str = "unknown",
    max_new_tokens: int = 32,
    max_test_samples: Optional[int] = None,
) -> DatasetResult:
    """
    Evaluate the current state of `trainer` (with its vector library) on
    test_data and return a DatasetResult.

    The trainer's vector library is NOT modified.
    """
    data = test_data
    if max_test_samples:
        data = data[:max_test_samples]

    if not data:
        return DatasetResult(
            dataset_name=dataset_name, accuracy=0.0, total=0, correct=0
        )

    questions = [s[0] for s in data]
    references = [s[1] for s in data]
    subjects = trainer.classifier.classify(questions)

    correct = 0
    predictions: List[Tuple[str, str, bool]] = []
    total_time_ms = 0.0

    for question, subject, reference in zip(questions, subjects, references):
        t0 = time.time()
        pred = trainer.infer(question, subject=subject, max_new_tokens=max_new_tokens)
        total_time_ms += (time.time() - t0) * 1000.0

        is_correct = score_fn(question, pred, reference)
        if is_correct:
            correct += 1
        predictions.append((pred, reference, is_correct))

    total = len(data)
    return DatasetResult(
        dataset_name=dataset_name,
        accuracy=correct / total,
        total=total,
        correct=correct,
        avg_inference_time_ms=total_time_ms / total,
        predictions=predictions,
    )


def evaluate_vanilla(
    trainer: OnlineTrainer,
    test_data: List[Sample],
    score_fn: ScoreFn,
    dataset_name: str = "unknown",
    max_new_tokens: int = 32,
    max_test_samples: Optional[int] = None,
) -> DatasetResult:
    """
    Evaluate the base model without any intervention.
    Temporarily clears the vector library.
    """
    saved = trainer.library.snapshot()
    trainer.library.entries = []
    try:
        result = evaluate_dataset(
            trainer, test_data, score_fn,
            dataset_name=f"{dataset_name}_vanilla",
            max_new_tokens=max_new_tokens,
            max_test_samples=max_test_samples,
        )
    finally:
        trainer.library.restore(saved)
    return result


# --------------------------------------------------------------------------- #
# Full experiment runner
# --------------------------------------------------------------------------- #

def run_experiment(
    trainer: OnlineTrainer,
    train_data: List[Sample],
    test_data: List[Sample],
    score_fn: ScoreFn,
    dataset_name: str = "unknown",
    max_new_tokens: int = 32,
    max_train_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
) -> ExperimentResult:
    """
    Full experiment:
      1. Evaluate vanilla baseline (no adaptation)
      2. Train OSVO online
      3. Evaluate OSVO

    Returns an ExperimentResult with all metrics.
    """
    logger.info("=== Experiment: %s ===", dataset_name)

    # Vanilla baseline
    logger.info("Evaluating vanilla baseline ...")
    vanilla_result = evaluate_vanilla(
        trainer, test_data, score_fn,
        dataset_name=dataset_name,
        max_new_tokens=max_new_tokens,
        max_test_samples=max_test_samples,
    )
    logger.info("Vanilla accuracy: %.4f", vanilla_result.accuracy)

    # OSVO online training
    logger.info("Running OSVO training ...")
    training_log = trainer.train(
        train_data, score_fn,
        max_samples=max_train_samples or trainer.cfg.max_train_samples,
    )

    # OSVO evaluation
    logger.info("Evaluating OSVO ...")
    osvo_result = evaluate_dataset(
        trainer, test_data, score_fn,
        dataset_name=dataset_name,
        max_new_tokens=max_new_tokens,
        max_test_samples=max_test_samples,
    )
    logger.info("OSVO accuracy: %.4f (Δ %+.4f)",
                osvo_result.accuracy,
                osvo_result.accuracy - vanilla_result.accuracy)

    return ExperimentResult(
        dataset_name=dataset_name,
        vanilla=vanilla_result,
        osvo=osvo_result,
        training_log=training_log,
    )


# --------------------------------------------------------------------------- #
# Context-length tracker (for Figure 1 in the paper)
# --------------------------------------------------------------------------- #

class ContextLengthTracker:
    """
    Utility to record the system-prompt length (in tokens) at each training
    step for a text-based baseline (MNL).  Produces data for the
    context-explosion analysis figure.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.records: List[Dict] = []

    def record(self, step: int, system_prompt: str) -> int:
        n_tokens = len(self.tokenizer.encode(system_prompt))
        self.records.append({"step": step, "prompt_tokens": n_tokens})
        return n_tokens

    def to_list(self) -> List[Dict]:
        return list(self.records)
