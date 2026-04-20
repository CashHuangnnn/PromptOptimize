from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from .benchmarks import BaseBenchmark, build_benchmark
from .hashing_embedder import HashingEmbedder
from .hf_model import HFSteeringModel
from .memory import TextMemory, VectorMemory
from .schemas import Sample
from .steering import RolloutConfig, RolloutVectorBuilder, SteeringConfig, serialize_diff_result
from .subjects import SubjectClassifier
from .utils import batched, ensure_dir, load_json, mean, save_json, save_jsonl, set_seed


NOTE_PROMPT = """You are writing a compact mistake note for future inference.

Subject: {subject}

Below are failures produced by the current model:
{error_context}

Write a short reusable note with:
1. applicability condition
2. what to do
3. what to avoid

Keep it under {max_chars} characters.
"""


class GenerationBackend:
    def __init__(self, model: HFSteeringModel):
        self.model = model

    def generate(
        self,
        prompts: List[str],
        system_prompts: Optional[List[str]] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        do_sample: bool = False,
        intervention=None,
        num_return_sequences: int = 1,
    ) -> List[str]:
        rendered = []
        if system_prompts is None:
            system_prompts = [""] * len(prompts)
        for prompt, system_prompt in zip(prompts, system_prompts):
            rendered.append(self.model.render_prompt(prompt, system_prompt))
        if intervention is None:
            return self.model.generate(
                rendered,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
            )
        with intervention.intervene(token_position=-1):
            return self.model.generate(
                rendered,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
            )

    def generate_single(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        do_sample: bool = False,
        intervention=None,
    ) -> str:
        responses = self.generate(
            [prompt],
            [system_prompt],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            intervention=intervention,
            num_return_sequences=1,
        )
        return responses[0] if responses else ""


class WhyNotTextRunner:
    def __init__(self, config_path: str):
        self.config = load_json(config_path)
        set_seed(int(self.config.get("seed", 42)))
        self.project_dir = Path(config_path).resolve().parents[1]
        self.results_dir = ensure_dir(self.project_dir / self.config.get("results_dir", "results"))
        self.embedder = HashingEmbedder(dim=int(self.config.get("embedding_dim", 1024)))

        model_cfg = self.config["model"]
        self.tuning_model = HFSteeringModel(
            model_name=str(model_cfg["model_name"]),
            dtype=str(model_cfg.get("dtype", "bfloat16")),
            device=str(model_cfg.get("device", "cuda")),
        )
        self.tuning_backend = GenerationBackend(self.tuning_model)
        self.tuner_backend = self.tuning_backend
        self.subject_classifier = SubjectClassifier(self.tuner_backend)
        self.benchmark: BaseBenchmark = build_benchmark(self.config["benchmark"])

    def run(self) -> Dict[str, object]:
        benchmark_bundle = self.benchmark.load(
            max_train=self.config["benchmark"].get("max_train"),
            max_eval=self.config["benchmark"].get("max_eval"),
        )
        summary: Dict[str, object] = {
            "benchmark": benchmark_bundle.name,
            "methods": {},
        }
        for method_cfg in self.config["methods"]:
            method_name = method_cfg["name"]
            result = self._run_method(method_cfg, benchmark_bundle.train_samples, benchmark_bundle.eval_samples)
            summary["methods"][method_name] = result
            save_json(result, self.results_dir / f"{method_name}.json")
        save_json(summary, self.results_dir / "summary.json")
        return summary

    def _build_steering_configs(self, method_cfg: Dict[str, object]) -> Tuple[RolloutConfig, SteeringConfig]:
        rollout_cfg = method_cfg.get("rollout", {})
        steering_cfg = method_cfg.get("vector", {})
        return (
            RolloutConfig(
                num_rollouts=int(rollout_cfg.get("num_rollouts", 6)),
                temperature=float(rollout_cfg.get("temperature", 0.8)),
                top_p=float(rollout_cfg.get("top_p", 0.9)),
                max_rollout_tokens=int(rollout_cfg.get("max_rollout_tokens", 32)),
                use_reread_fallback=bool(rollout_cfg.get("use_reread_fallback", True)),
                repetition_penalty=float(rollout_cfg.get("repetition_penalty", 1.0)),
            ),
            SteeringConfig(
                layer_scope=str(steering_cfg.get("layer_scope", "first_n")),
                num_layers=int(steering_cfg.get("num_layers", 5)),
                scaling_method=str(steering_cfg.get("scaling_method", "max_norm")),
                intervention_strength=float(steering_cfg.get("strength", 0.2)),
                components=list(steering_cfg.get("components", ["mlp_act", "attn_out"])),
                prefill_only=bool(steering_cfg.get("prefill_only", True)),
                custom_layers=steering_cfg.get("custom_layers"),
                steering_token_position=int(steering_cfg.get("token_position", -1)),
                use_grouped_normalization=bool(steering_cfg.get("grouped_normalization", False)),
                intervention_type=str(steering_cfg.get("intervention_type", "add")),
            ),
        )

    def _run_method(self, method_cfg: Dict[str, object], train_samples: List[Sample], eval_samples: List[Sample]) -> Dict[str, object]:
        text_memory = TextMemory(self.embedder)
        vector_memory = VectorMemory(self.embedder)
        train_log: List[Dict[str, object]] = []
        if method_cfg["name"] != "no_adaptation":
            for step, batch in enumerate(
                tqdm(
                    list(batched(train_samples, int(method_cfg.get("batch_size", 8)))),
                    desc=f"Train:{method_cfg['name']}",
                ),
                start=1,
            ):
                batch_result = self._process_batch(step, batch, method_cfg, text_memory, vector_memory)
                train_log.append(batch_result)
                max_batches = method_cfg.get("max_train_batches")
                if max_batches and step >= int(max_batches):
                    break
        evaluation = self._evaluate(eval_samples, method_cfg, text_memory, vector_memory)
        if method_cfg.get("persist_memory", True):
            method_dir = ensure_dir(self.results_dir / method_cfg["name"])
            save_jsonl(text_memory.export(), method_dir / "text_memory.jsonl")
            save_jsonl(vector_memory.export(), method_dir / "vector_memory.jsonl")
        return {
            "config": method_cfg,
            "train_log": train_log,
            "evaluation": evaluation,
            "text_memory_size": len(text_memory.entries),
            "vector_memory_size": len(vector_memory.entries),
        }

    def _system_prompt_for_subject(self, subject: str, question: str, method_cfg: Dict[str, object], text_memory: TextMemory) -> str:
        if not method_cfg.get("text_memory", False):
            return str(method_cfg.get("base_system_prompt", "")).strip()
        hits = text_memory.retrieve(
            subject,
            top_k=int(method_cfg.get("retrieval_top_k", 3)),
            threshold=float(method_cfg.get("retrieval_threshold", 0.2)),
        )
        return text_memory.build_prompt(hits, base_system_prompt=str(method_cfg.get("base_system_prompt", "")))

    def _intervention_for_subject(self, subject: str, method_cfg: Dict[str, object], vector_memory: VectorMemory):
        if not method_cfg.get("vector_memory", False):
            return None
        hits = vector_memory.retrieve(
            subject,
            top_k=int(method_cfg.get("retrieval_top_k", 3)),
            threshold=float(method_cfg.get("retrieval_threshold", 0.2)),
        )
        _, steering_cfg = self._build_steering_configs(method_cfg)
        return vector_memory.build_intervention(self.tuning_model, steering_cfg, hits)

    def _predict_batch(
        self,
        samples: List[Sample],
        subjects: List[str],
        method_cfg: Dict[str, object],
        text_memory: TextMemory,
        vector_memory: VectorMemory,
    ) -> List[str]:
        outputs: List[str] = []
        max_new_tokens = int(method_cfg.get("generation_max_new_tokens", 64))
        temperature = float(method_cfg.get("generation_temperature", 0.0))
        for sample, subject in zip(samples, subjects):
            system_prompt = self._system_prompt_for_subject(subject, sample.question, method_cfg, text_memory)
            intervention = self._intervention_for_subject(subject, method_cfg, vector_memory)
            outputs.append(
                self.tuning_backend.generate_single(
                    sample.question,
                    system_prompt=system_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    intervention=intervention,
                )
            )
        return outputs

    def _build_error_context(self, samples: List[Sample], predictions: List[str]) -> str:
        parts: List[str] = []
        for idx, (sample, prediction) in enumerate(zip(samples, predictions), start=1):
            parts.append(
                f"Example {idx}\nQuestion: {sample.question}\nModel answer: {prediction}\nReference answer: {sample.answer}\n"
            )
        return "\n".join(parts)

    def _generate_note(self, subject: str, samples: List[Sample], predictions: List[str], max_chars: int) -> str:
        prompt = NOTE_PROMPT.format(
            subject=subject,
            error_context=self._build_error_context(samples, predictions),
            max_chars=max_chars,
        )
        note = self.tuner_backend.generate_single(prompt, max_new_tokens=max(96, max_chars // 3), temperature=0.2)
        return (note or "")[:max_chars].strip()

    def _prepare_vector_samples(
        self,
        samples: List[Sample],
        subject: str,
        method_cfg: Dict[str, object],
        text_memory: TextMemory,
    ) -> List[Sample]:
        prepared: List[Sample] = []
        system_prompt = self._system_prompt_for_subject(subject, samples[0].question, method_cfg, text_memory)
        for sample in samples:
            prepared.append(
                Sample(
                    sample_id=sample.sample_id,
                    question=self.tuning_model.render_prompt(sample.question, system_prompt),
                    answer=sample.answer,
                    wrong_answer=sample.wrong_answer,
                    subject=subject,
                    metadata=deepcopy(sample.metadata),
                )
            )
        return prepared

    def _compare_batch(
        self,
        samples: List[Sample],
        updated_outputs: List[str],
        baseline_outputs: List[str],
    ) -> Dict[str, object]:
        wins = 0
        losses = 0
        ties = 0
        comparisons = []
        for sample, updated, baseline in zip(samples, updated_outputs, baseline_outputs):
            verdict = self.benchmark.compare_answers(updated, baseline, sample, judge_backend=self.tuner_backend)
            comparisons.append({"sample_id": sample.sample_id, "verdict": verdict})
            if verdict == [1.0, 0.0]:
                wins += 1
            elif verdict == [0.0, 1.0]:
                losses += 1
            else:
                ties += 1
        return {
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "accept": wins > losses and ties != len(samples),
            "comparisons": comparisons,
        }

    def _process_batch(
        self,
        step: int,
        batch: List[Sample],
        method_cfg: Dict[str, object],
        text_memory: TextMemory,
        vector_memory: VectorMemory,
    ) -> Dict[str, object]:
        subjects = self.subject_classifier.classify([sample.question for sample in batch])
        baseline_outputs = self._predict_batch(batch, subjects, method_cfg, text_memory, vector_memory)
        failures = [
            idx
            for idx, (sample, output) in enumerate(zip(batch, baseline_outputs))
            if not self.benchmark.score_prediction(output, sample, judge_backend=self.tuner_backend)
        ]
        if not failures:
            return {"step": step, "status": "skip_no_failures"}

        next_text_memory = text_memory.clone()
        next_vector_memory = vector_memory.clone()
        rollout_cfg, steering_cfg = self._build_steering_configs(method_cfg)
        builder = RolloutVectorBuilder(self.tuning_model, rollout_cfg, steering_cfg)

        grouped: Dict[str, List[int]] = {}
        for idx in failures:
            grouped.setdefault(subjects[idx], []).append(idx)

        added_text = 0
        added_vectors = 0
        for subject, indices in grouped.items():
            subject_samples = [batch[idx] for idx in indices]
            subject_predictions = [baseline_outputs[idx] for idx in indices]
            if method_cfg.get("text_memory", False):
                note = self._generate_note(
                    subject,
                    subject_samples,
                    subject_predictions,
                    max_chars=int(method_cfg.get("text_note_max_chars", 512)),
                )
                if note:
                    next_text_memory.add_entry(subject, note, metadata={"step": step, "size": len(indices)})
                    added_text += 1
            if method_cfg.get("vector_memory", False):
                prepared = self._prepare_vector_samples(subject_samples, subject, method_cfg, text_memory)
                built = builder.build(
                    prepared,
                    response_scorer=lambda response, sample: self.benchmark.score_prediction(response, sample, judge_backend=self.tuner_backend),
                    reread_weight=float(method_cfg.get("reread_weight", 0.5)),
                )
                if built is not None:
                    diff_result, stats, layer_indices = built
                    payload = serialize_diff_result(
                        diff_result,
                        layer_indices=layer_indices,
                        scaling_method=steering_cfg.scaling_method,
                        subject=subject,
                        stats=stats,
                        summary=f"step={step} failures={len(indices)}",
                    )
                    next_vector_memory.add_entry(payload, metadata={"step": step, "size": len(indices)})
                    added_vectors += 1

        if not method_cfg.get("accept_if_improves", True):
            text_memory.entries = next_text_memory.entries
            vector_memory.entries = next_vector_memory.entries
            return {"step": step, "status": "accepted_without_filter", "added_text": added_text, "added_vectors": added_vectors}

        updated_outputs = self._predict_batch(batch, subjects, method_cfg, next_text_memory, next_vector_memory)
        comparison = self._compare_batch(batch, updated_outputs, baseline_outputs)
        if comparison["accept"]:
            text_memory.entries = next_text_memory.entries
            vector_memory.entries = next_vector_memory.entries
            status = "accepted"
        else:
            status = "rejected"
        return {
            "step": step,
            "status": status,
            "added_text": added_text,
            "added_vectors": added_vectors,
            "wins": comparison["wins"],
            "losses": comparison["losses"],
            "ties": comparison["ties"],
        }

    def _evaluate(
        self,
        eval_samples: List[Sample],
        method_cfg: Dict[str, object],
        text_memory: TextMemory,
        vector_memory: VectorMemory,
    ) -> Dict[str, object]:
        subjects = self.subject_classifier.classify([sample.question for sample in eval_samples])
        outputs = self._predict_batch(eval_samples, subjects, method_cfg, text_memory, vector_memory)
        correctness = [
            self.benchmark.score_prediction(output, sample, judge_backend=self.tuner_backend)
            for sample, output in zip(eval_samples, outputs)
        ]
        accuracy = mean([1.0 if item else 0.0 for item in correctness])
        return {
            "accuracy": accuracy,
            "correct": sum(correctness),
            "total": len(eval_samples),
            "subjects": subjects,
        }
