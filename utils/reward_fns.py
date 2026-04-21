"""
Task-specific score/reward functions.

Each function has signature:
    score_fn(question: str, prediction: str, reference: str) -> bool

Returning True means the prediction is correct.
"""
from __future__ import annotations

import re
from typing import Callable

# Import accuracy helpers from ORBIT through the compat shim.
from OSVO.compat import (
    compute_accuracy,
    is_ifeval_reference,
    compute_ifeval_accuracy,
)

ScoreFn = Callable[[str, str, str], bool]


# --------------------------------------------------------------------------- #
# Generic exact-match scorer (covers most ORBIT datasets)
# --------------------------------------------------------------------------- #
def exact_match_score(question: str, prediction: str, reference: str) -> bool:
    """
    Normalised exact-match.  Handles \\boxed{} extraction and single-char
    answers (A/B/C/D) automatically via ORBIT's compute_accuracy.
    """
    if is_ifeval_reference(reference):
        correct, _ = compute_ifeval_accuracy(prediction, reference)
        return correct
    return compute_accuracy(prediction, reference)


# --------------------------------------------------------------------------- #
# Mind2Web: LLM-as-judge  (requires an async call to a judge model)
# --------------------------------------------------------------------------- #
def make_mind2web_score_fn(judge_fn: Callable[[str, str, str], bool]) -> ScoreFn:
    """
    Wrap a blocking LLM judge call into the standard ScoreFn interface.

    Args:
        judge_fn: function(question, prediction, reference) -> bool
                  Typically calls the tuner model to compare.
    """
    def score(question: str, prediction: str, reference: str) -> bool:
        return judge_fn(question, prediction, reference)
    return score


# --------------------------------------------------------------------------- #
# GSM8K / MATH: extract the last number and compare
# --------------------------------------------------------------------------- #
def _extract_number(text: str) -> str:
    """Extract the last integer or decimal from a string."""
    # Try \\boxed{} first
    boxed = re.search(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        return boxed.group(1).strip().replace(",", "")
    # Fall back to last number in text
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


def math_score(question: str, prediction: str, reference: str) -> bool:
    pred_num = _extract_number(prediction)
    ref_num = _extract_number(reference)
    if not pred_num or not ref_num:
        return False
    try:
        return abs(float(pred_num) - float(ref_num)) < 1e-6
    except ValueError:
        return pred_num == ref_num


# --------------------------------------------------------------------------- #
# Factory: get a score_fn by dataset name
# --------------------------------------------------------------------------- #
def get_score_fn(dataset_name: str, **kwargs) -> ScoreFn:
    """
    Return the appropriate score function for a dataset.

    For 'mind2web', pass judge_fn=<callable> in kwargs.
    """
    dataset_name = dataset_name.lower()
    if dataset_name in {"gsm8k", "math500"}:
        return math_score
    if dataset_name == "mind2web":
        judge_fn = kwargs.get("judge_fn")
        if judge_fn is None:
            raise ValueError("mind2web requires judge_fn keyword argument")
        return make_mind2web_score_fn(judge_fn)
    # Default covers: copa, boolq, sst2, sst5, mmlu, winogrande, truthfulqa
    return exact_match_score
