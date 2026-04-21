"""
OnlineTrainer: the core OSVO algorithm.

Algorithm (per batch)
---------------------
1. Classify questions → subjects
2. Infer with current vector library (baseline)
3. Identify failures; group by subject
4. For each subject: build steering vector via ORC + CSS
5. Save library snapshot, apply candidate updates
6. Validate on held-out val_data (random sample)
7. Accept if accuracy improves, else rollback

One-shot mode (ablation)
------------------------
Set osvo_config.use_one_shot = True to skip the online loop and instead
build one global vector from all training data at once (≈ ORBIT behaviour).
"""
from __future__ import annotations

import logging
import random
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

from OSVO.compat import (
    RolloutConfig,
    InterventionConfig,
    RolloutGenerator,
    ContinuousDiffCalculator,
    DiffVectorResult,
)
from OSVO.config import OSVOConfig
from OSVO.subject_classifier import SubjectClassifier
from OSVO.vector_library import VectorLibrary
from OSVO.utils.bge_client import BGEClient

logger = logging.getLogger(__name__)

# Type aliases
Sample = Tuple[str, str, str]          # (question, correct_answer, wrong_answer)
ScoreFn = Callable[[str, str, str], bool]  # (question, prediction, reference) -> bool


# --------------------------------------------------------------------------- #
# OnlineTrainer
# --------------------------------------------------------------------------- #

class OnlineTrainer:
    """
    Online Subject-conditioned Vector Optimisation trainer.

    Parameters
    ----------
    model:                ModelWrapper from ORBIT.
    rollout_config:       Controls rollout generation (ORC).
    intervention_config:  Controls activation intervention (CSS / layer scope).
    osvo_config:          OSVO-specific hyper-parameters.
    subject_classifier:   Optional pre-built classifier; created if None.
    vector_library:       Optional pre-built library; created if None.
    bge_client:           Optional pre-built BGE client; created if None.
    """

    def __init__(
        self,
        model,
        rollout_config: RolloutConfig,
        intervention_config: InterventionConfig,
        osvo_config: OSVOConfig,
        subject_classifier: Optional[SubjectClassifier] = None,
        vector_library: Optional[VectorLibrary] = None,
        bge_client: Optional[BGEClient] = None,
    ):
        self.model = model
        self.rollout_config = rollout_config
        self.intervention_config = intervention_config
        self.cfg = osvo_config

        self.rollout_gen = RolloutGenerator(model, rollout_config)
        self.diff_calc = ContinuousDiffCalculator(
            model, intervention_config,
            format_type=rollout_config.format_type,
            enable_thinking=rollout_config.enable_thinking,
        )

        # Optionally override subject with a fixed global label (ablation)
        global_subj = "global" if osvo_config.use_global_subject else None

        self.classifier = subject_classifier or SubjectClassifier(
            base_url=osvo_config.classifier_base_url,
            model_name=osvo_config.classifier_model_name,
            api_key=osvo_config.classifier_api_key,
            temperature=osvo_config.classifier_temperature,
            max_tokens=osvo_config.classifier_max_tokens,
            global_subject=global_subj,
        )

        bge = bge_client or BGEClient(
            base_url=osvo_config.bge_base_url,
            model_name=osvo_config.bge_model_name,
            api_key=osvo_config.bge_api_key,
        )

        self.library = vector_library or VectorLibrary(
            bge_client=bge,
            retrieval_top_k=osvo_config.retrieval_top_k,
            retrieval_threshold=osvo_config.retrieval_threshold,
            merge_strategy=osvo_config.merge_strategy,
        )

        self.step = 0
        self._training_log: List[Dict] = []

    # ------------------------------------------------------------------ #
    # Public: train
    # ------------------------------------------------------------------ #

    def train(
        self,
        train_data: List[Sample],
        score_fn: ScoreFn,
        max_samples: Optional[int] = None,
    ) -> List[Dict]:
        """
        Run the online training loop over train_data.

        Returns the per-step log.
        """
        random.seed(self.cfg.seed)

        data = train_data
        if max_samples:
            data = data[:max_samples]

        # Split into train / validation
        val_size = int(len(data) * self.cfg.val_split_ratio)
        val_data = data[:val_size]
        train_subset = data[val_size:]

        logger.info(
            "OSVO training: %d train samples, %d val samples",
            len(train_subset), len(val_data),
        )

        # ---------------------------------------------------------------- #
        # One-shot mode (ablation: disables online updates, mimics ORBIT)   #
        # ---------------------------------------------------------------- #
        if self.cfg.use_one_shot:
            return self._one_shot_build(train_subset, score_fn)

        # ---------------------------------------------------------------- #
        # Online mode                                                        #
        # ---------------------------------------------------------------- #
        bs = self.cfg.batch_size
        for batch_start in range(0, len(train_subset), bs):
            batch = train_subset[batch_start: batch_start + bs]
            result = self._process_batch(batch, val_data, score_fn)
            self.step += 1
            self._training_log.append({"step": self.step, **result})

            if self.step % self.cfg.log_interval == 0:
                logger.info(
                    "Step %d | status=%s | library_size=%d",
                    self.step, result.get("status"), len(self.library.entries),
                )

        return self._training_log

    # ------------------------------------------------------------------ #
    # Public: infer a single question
    # ------------------------------------------------------------------ #

    def infer(
        self,
        question: str,
        subject: Optional[str] = None,
        max_new_tokens: int = 32,
    ) -> str:
        """
        Generate a response for one question, applying the best-matching
        steering vector from the library (if any).
        """
        if subject is None:
            subject = self.classifier.classify([question])[0]

        hits = self.library.retrieve(subject)
        intervention = self.library.build_intervention(
            self.model, self.intervention_config, hits
        )

        if intervention is not None:
            responses = intervention.generate_with_intervention(
                question, max_new_tokens=max_new_tokens, do_sample=False,
            )
            return responses if isinstance(responses, str) else responses[0]
        else:
            return self.model.generate(
                question, max_new_tokens=max_new_tokens, do_sample=False
            )[0]

    # ------------------------------------------------------------------ #
    # Internal: process one batch
    # ------------------------------------------------------------------ #

    def _process_batch(
        self,
        batch: List[Sample],
        val_data: List[Sample],
        score_fn: ScoreFn,
    ) -> Dict:
        questions = [s[0] for s in batch]
        references = [s[1] for s in batch]

        # Step 1: classify subjects
        subjects = self.classifier.classify(questions)

        # Step 2: baseline inference
        baseline_preds = self._infer_batch(questions, subjects)

        # Step 3: identify failures
        failures = [
            i for i, (pred, ref) in enumerate(zip(baseline_preds, references))
            if not score_fn(questions[i], pred, ref)
        ]

        if not failures:
            return {"status": "skip_no_failures", "n_failures": 0}

        # Step 4: group failures by subject
        subject_failures: Dict[str, List[Sample]] = defaultdict(list)
        for idx in failures:
            subject_failures[subjects[idx]].append(batch[idx])

        # Step 5: build candidate vectors per subject
        candidate_updates: Dict[str, Tuple[DiffVectorResult, int]] = {}
        for subject, samples in subject_failures.items():
            result = self._build_subject_vector(subject, samples, score_fn)
            if result is not None:
                diff_result, n_pairs = result
                candidate_updates[subject] = (diff_result, n_pairs)

        if not candidate_updates:
            return {"status": "skip_no_vectors", "n_failures": len(failures)}

        # Step 6: snapshot, apply candidates, validate, rollback if needed
        if self.cfg.accept_if_improves:
            saved = self.library.snapshot()

            for subject, (diff_result, n_pairs) in candidate_updates.items():
                self.library.add_or_merge(
                    subject=subject,
                    diff_result=diff_result,
                    layer_indices=self.diff_calc.layer_indices,
                    scaling_method=self.intervention_config.scaling_method,
                    num_samples=n_pairs,
                    step=self.step,
                )

            acc_before = self._eval_accuracy(
                val_data, score_fn, library_override=saved
            )
            acc_after = self._eval_accuracy(val_data, score_fn)

            if acc_after <= acc_before:
                self.library.restore(saved)
                return {
                    "status": "rejected",
                    "n_failures": len(failures),
                    "val_before": acc_before,
                    "val_after": acc_after,
                }

            return {
                "status": "accepted",
                "n_failures": len(failures),
                "n_subjects": len(candidate_updates),
                "val_before": acc_before,
                "val_after": acc_after,
            }
        else:
            # No quality control: always accept (ablation)
            for subject, (diff_result, n_pairs) in candidate_updates.items():
                self.library.add_or_merge(
                    subject=subject,
                    diff_result=diff_result,
                    layer_indices=self.diff_calc.layer_indices,
                    scaling_method=self.intervention_config.scaling_method,
                    num_samples=n_pairs,
                    step=self.step,
                )
            return {
                "status": "accepted_no_filter",
                "n_failures": len(failures),
                "n_subjects": len(candidate_updates),
            }

    # ------------------------------------------------------------------ #
    # Internal: build steering vector for one subject's failures
    # ------------------------------------------------------------------ #

    def _build_subject_vector(
        self,
        subject: str,
        samples: List[Sample],
        score_fn: ScoreFn,
    ) -> Optional[Tuple[DiffVectorResult, int]]:
        """
        Run ORC rollout on each sample, collect all contrastive pairs,
        and aggregate into a single DiffVectorResult.

        Returns (DiffVectorResult, total_pair_count) or None if no pairs.
        """
        all_diffs = []
        reread_flags = []
        pairs_per_question = []

        for question, correct_ans, wrong_ans in samples:
            if self.cfg.use_teacher_forced_pairs:
                # Ablation: teacher-forced pairs, skip rollout
                if not wrong_ans:
                    continue
                try:
                    diff = self.diff_calc.compute_pair_diff(
                        question, correct_ans, wrong_ans,
                        components=self.intervention_config.components,
                    )
                    all_diffs.append(diff)
                    reread_flags.append(False)
                    pairs_per_question.append(1)
                except Exception as exc:
                    logger.warning("Teacher-forced diff failed: %s", exc)
            else:
                # Normal ORC rollout
                rollout_result = self.rollout_gen.build_contrastive_pairs(
                    question, correct_ans, wrong_ans
                )
                if not rollout_result.contrastive_pairs:
                    continue

                q_pair_count = 0
                questions_batch, positives_batch, negatives_batch, rr_batch = (
                    [], [], [], []
                )
                for pair in rollout_result.contrastive_pairs:
                    questions_batch.append(question)
                    positives_batch.append(pair.positive)
                    negatives_batch.append(pair.negative)
                    rr_batch.append(pair.used_reread)

                try:
                    batch_diffs = self.diff_calc.compute_batch_pair_diffs(
                        questions_batch, positives_batch, negatives_batch,
                        components=self.intervention_config.components,
                    )
                    all_diffs.extend(batch_diffs)
                    reread_flags.extend(rr_batch)
                    q_pair_count = len(batch_diffs)
                except Exception as exc:
                    logger.warning("Batch diff failed for subject=%r: %s", subject, exc)
                    continue

                if q_pair_count > 0:
                    pairs_per_question.append(q_pair_count)

        if not all_diffs:
            return None

        reread_weight = getattr(self.rollout_config, "reread_weight", 0.5)

        if self.intervention_config.use_grouped_normalization:
            diff_result = self.diff_calc.aggregate_diffs_grouped(
                all_diffs, pairs_per_question, reread_flags, reread_weight
            )
        else:
            diff_result = self.diff_calc.aggregate_diffs(
                all_diffs, reread_flags, reread_weight
            )

        return diff_result, len(all_diffs)

    # ------------------------------------------------------------------ #
    # Internal: batch inference with vector library
    # ------------------------------------------------------------------ #

    def _infer_batch(
        self,
        questions: List[str],
        subjects: List[str],
        max_new_tokens: int = 32,
        library_override=None,
    ) -> List[str]:
        """
        Generate responses for a batch.
        Each question gets its own subject-specific intervention (if available).
        library_override: pass a snapshot list to use a different library state.
        """
        lib = self.library
        if library_override is not None:
            # Temporarily replace library entries for this evaluation
            real_entries = self.library.entries
            self.library.entries = library_override
            lib = self.library

        predictions = []
        try:
            for question, subject in zip(questions, subjects):
                hits = lib.retrieve(subject)
                intervention = lib.build_intervention(
                    self.model, self.intervention_config, hits
                )
                if intervention is not None:
                    resp = intervention.generate_with_intervention(
                        question, max_new_tokens=max_new_tokens, do_sample=False,
                    )
                    predictions.append(
                        resp if isinstance(resp, str) else resp[0]
                    )
                else:
                    predictions.append(
                        self.model.generate(
                            question, max_new_tokens=max_new_tokens, do_sample=False
                        )[0]
                    )
        finally:
            if library_override is not None:
                self.library.entries = real_entries

        return predictions

    # ------------------------------------------------------------------ #
    # Internal: evaluate accuracy on a dataset
    # ------------------------------------------------------------------ #

    def _eval_accuracy(
        self,
        data: List[Sample],
        score_fn: ScoreFn,
        library_override=None,
    ) -> float:
        """
        Evaluate accuracy on (a sample of) data, optionally with a different
        library state.
        """
        if not data:
            return 0.0

        sample = data
        if self.cfg.val_sample_size and len(data) > self.cfg.val_sample_size:
            sample = random.sample(data, self.cfg.val_sample_size)

        questions = [s[0] for s in sample]
        references = [s[1] for s in sample]
        subjects = self.classifier.classify(questions)

        preds = self._infer_batch(
            questions, subjects, library_override=library_override
        )

        correct = sum(
            1 for q, pred, ref in zip(questions, preds, references)
            if score_fn(q, pred, ref)
        )
        return correct / len(sample)

    # ------------------------------------------------------------------ #
    # Internal: one-shot build (ablation mimicking ORBIT)
    # ------------------------------------------------------------------ #

    def _one_shot_build(
        self,
        train_data: List[Sample],
        score_fn: ScoreFn,
    ) -> List[Dict]:
        """Build a single global vector from all training data (no rollback)."""
        logger.info("OSVO one-shot mode: building global vector from %d samples", len(train_data))
        all_diffs = []
        reread_flags = []
        pairs_per_question = []

        for question, correct_ans, wrong_ans in train_data:
            rollout_result = self.rollout_gen.build_contrastive_pairs(
                question, correct_ans, wrong_ans
            )
            if not rollout_result.contrastive_pairs:
                continue

            q_batch_q, q_batch_pos, q_batch_neg, q_batch_rr = [], [], [], []
            for pair in rollout_result.contrastive_pairs:
                q_batch_q.append(question)
                q_batch_pos.append(pair.positive)
                q_batch_neg.append(pair.negative)
                q_batch_rr.append(pair.used_reread)

            try:
                diffs = self.diff_calc.compute_batch_pair_diffs(
                    q_batch_q, q_batch_pos, q_batch_neg,
                    components=self.intervention_config.components,
                )
                all_diffs.extend(diffs)
                reread_flags.extend(q_batch_rr)
                pairs_per_question.append(len(diffs))
            except Exception as exc:
                logger.warning("One-shot diff failed: %s", exc)

        if not all_diffs:
            return [{"step": 0, "status": "no_pairs"}]

        reread_weight = getattr(self.rollout_config, "reread_weight", 0.5)
        if self.intervention_config.use_grouped_normalization:
            diff_result = self.diff_calc.aggregate_diffs_grouped(
                all_diffs, pairs_per_question, reread_flags, reread_weight
            )
        else:
            diff_result = self.diff_calc.aggregate_diffs(
                all_diffs, reread_flags, reread_weight
            )

        self.library.add_or_merge(
            subject="global",
            diff_result=diff_result,
            layer_indices=self.diff_calc.layer_indices,
            scaling_method=self.intervention_config.scaling_method,
            num_samples=len(all_diffs),
            step=0,
        )

        return [{"step": 0, "status": "one_shot_built", "n_pairs": len(all_diffs)}]
