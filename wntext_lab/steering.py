from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch import nn

from .schemas import Sample


@dataclass
class SteeringConfig:
    layer_scope: str = "first_n"
    num_layers: int = 5
    scaling_method: str = "max_norm"
    intervention_strength: float = 0.2
    components: List[str] = field(default_factory=lambda: ["mlp_act", "attn_out"])
    prefill_only: bool = True
    custom_layers: Optional[List[int]] = None
    steering_token_position: int = -1
    use_grouped_normalization: bool = False
    intervention_type: str = "add"


@dataclass
class RolloutConfig:
    num_rollouts: int = 6
    temperature: float = 0.8
    top_p: float = 0.9
    max_rollout_tokens: int = 32
    use_reread_fallback: bool = True
    repetition_penalty: float = 1.0


@dataclass
class DiffVectorResult:
    diff_vectors: Dict[str, torch.Tensor]
    scaling_weights: Dict[str, torch.Tensor]
    sample_count: int
    pair_count: int
    reread_sample_count: int


class ActivationIntervention:
    def __init__(self, model, config: SteeringConfig, diff_result: DiffVectorResult):
        self.model = model
        self.config = config
        self.diff_result = diff_result
        self._initial_seq_len_ref: List[Optional[int]] = [None]
        self._intervention_vectors = self._build_vectors()

    def _build_vectors(self) -> Dict[str, torch.Tensor]:
        vectors: Dict[str, torch.Tensor] = {}
        targets = [self.model.layer_pattern.get(component, component) for component in self.config.components]
        for name, beta in self.diff_result.scaling_weights.items():
            if not any(target in name for target in targets):
                continue
            vectors[name] = (self.config.intervention_strength * beta).to(self.model.device).to(self.model.dtype)
        return vectors

    def _get_module(self, name: str) -> nn.Module:
        return self.model._get_module(name)

    @staticmethod
    def _hook(
        module: nn.Module,
        inputs,
        output,
        intervention: torch.Tensor,
        prefill_only: bool,
        initial_seq_len_ref: List[Optional[int]],
        intervention_type: str,
        token_position: int,
    ):
        hidden = output[0] if isinstance(output, tuple) else output
        rest = output[1:] if isinstance(output, tuple) else None
        seq_len = hidden.shape[1]
        if prefill_only:
            if initial_seq_len_ref[0] is None:
                initial_seq_len_ref[0] = seq_len
            if seq_len != initial_seq_len_ref[0]:
                return output
        hidden = hidden.clone()
        target = token_position if token_position != -1 else -1
        vector = intervention.to(hidden.device)
        if intervention_type == "mul":
            hidden[:, target, :] = hidden[:, target, :] * (1.0 + vector)
        else:
            hidden[:, target, :] = hidden[:, target, :] + vector
        if rest is None:
            return hidden
        return (hidden,) + rest

    @contextmanager
    def intervene(self, token_position: int = -1):
        handles = []
        self._initial_seq_len_ref[0] = None
        try:
            for layer_name, vector in self._intervention_vectors.items():
                module = self._get_module(layer_name)
                handle = module.register_forward_hook(
                    partial(
                        self._hook,
                        intervention=vector,
                        prefill_only=self.config.prefill_only,
                        initial_seq_len_ref=self._initial_seq_len_ref,
                        intervention_type=self.config.intervention_type,
                        token_position=token_position,
                    )
                )
                handles.append(handle)
            yield
        finally:
            for handle in handles:
                handle.remove()
            self._initial_seq_len_ref[0] = None


class RolloutVectorBuilder:
    def __init__(self, model, rollout_config: RolloutConfig, steering_config: SteeringConfig):
        self.model = model
        self.rollout_config = rollout_config
        self.steering_config = steering_config

    def _layer_indices(self) -> List[int]:
        total = self.model.num_layers
        scope = self.steering_config.layer_scope
        n = self.steering_config.num_layers
        if scope == "all":
            return list(range(total))
        if scope == "last_n":
            return list(range(max(0, total - n), total))
        if scope == "custom" and self.steering_config.custom_layers:
            return [idx for idx in self.steering_config.custom_layers if 0 <= idx < total]
        return list(range(min(n, total)))

    def _compute_scaling(self, diff: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        method = self.steering_config.scaling_method
        if method == "l2_norm":
            norm = torch.norm(diff, p=2)
            return diff / torch.clamp(norm, min=eps)
        if method == "softmax":
            weights = torch.softmax(torch.abs(diff), dim=-1)
            return weights * torch.sign(diff) * diff.shape[-1]
        if method == "none":
            return diff
        max_val = torch.max(torch.abs(diff))
        return diff / torch.clamp(max_val, min=eps)

    def _score_rollout(self, sample: Sample, response: str, response_scorer: Callable[[str, Sample], bool]) -> bool:
        return bool(response_scorer(response, sample))

    def _pair_rollouts(self, sample: Sample, response_scorer: Callable[[str, Sample], bool]):
        responses = self.model.generate(
            sample.question,
            max_new_tokens=self.rollout_config.max_rollout_tokens,
            temperature=self.rollout_config.temperature,
            top_p=self.rollout_config.top_p,
            do_sample=True,
            num_return_sequences=self.rollout_config.num_rollouts,
            repetition_penalty=self.rollout_config.repetition_penalty,
        )
        positives: List[str] = []
        negatives: List[str] = []
        for resp in responses:
            if self._score_rollout(sample, resp, response_scorer):
                positives.append(resp)
            else:
                negatives.append(resp)
        used_reread = False
        if not positives and self.rollout_config.use_reread_fallback and sample.answer:
            positives.append(sample.answer)
            used_reread = True
        if not negatives and sample.wrong_answer:
            negatives.append(sample.wrong_answer)
        pairs = []
        for pos in positives:
            for neg in negatives:
                pairs.append((pos, neg, used_reread and pos == positives[0]))
        return pairs

    def _compute_pair_diffs(self, pairs_data: List[tuple[str, str, str, bool]]):
        if not pairs_data:
            return [], []
        layer_indices = self._layer_indices()
        components = self.steering_config.components
        all_texts: List[str] = []
        reread_flags: List[bool] = []
        for question, positive, negative, reread in pairs_data:
            all_texts.append(self.model.format_prompt(question, positive))
            all_texts.append(self.model.format_prompt(question, negative))
            reread_flags.append(reread)
        activations = self.model.get_activations(
            all_texts,
            layer_indices=layer_indices,
            components=components,
            token_position=self.steering_config.steering_token_position,
        )
        pair_diffs: List[Dict[str, torch.Tensor]] = []
        for idx in range(len(pairs_data)):
            pos_idx = 2 * idx
            neg_idx = 2 * idx + 1
            pair_diffs.append({name: tensor[pos_idx] - tensor[neg_idx] for name, tensor in activations.items()})
        return pair_diffs, reread_flags

    def _aggregate(self, pair_diffs: List[Dict[str, torch.Tensor]], reread_flags: List[bool], reread_weight: float, pairs_per_question: List[int]) -> Optional[DiffVectorResult]:
        if not pair_diffs:
            return None
        if self.steering_config.use_grouped_normalization and pairs_per_question:
            return self._aggregate_grouped(pair_diffs, reread_flags, reread_weight, pairs_per_question)
        layer_names = list(pair_diffs[0].keys())
        weights = torch.tensor(
            [reread_weight if flag else 1.0 for flag in reread_flags],
            dtype=pair_diffs[0][layer_names[0]].dtype,
        )
        total_weight = float(weights.sum().item())
        diff_vectors: Dict[str, torch.Tensor] = {}
        scaling_weights: Dict[str, torch.Tensor] = {}
        for layer in layer_names:
            stacked = torch.stack([item[layer] for item in pair_diffs])
            weighted = (weights.unsqueeze(0) @ stacked).squeeze(0) / max(total_weight, 1e-8)
            diff_vectors[layer] = weighted
            scaling_weights[layer] = self._compute_scaling(weighted)
        return DiffVectorResult(
            diff_vectors=diff_vectors,
            scaling_weights=scaling_weights,
            sample_count=len(pairs_per_question) if pairs_per_question else len(pair_diffs),
            pair_count=len(pair_diffs),
            reread_sample_count=sum(reread_flags),
        )

    def _aggregate_grouped(self, pair_diffs: List[Dict[str, torch.Tensor]], reread_flags: List[bool], reread_weight: float, pairs_per_question: List[int]) -> Optional[DiffVectorResult]:
        layer_names = list(pair_diffs[0].keys())
        grouped_vectors: Dict[str, List[torch.Tensor]] = {name: [] for name in layer_names}
        cursor = 0
        total_reread = 0
        for count in pairs_per_question:
            chunk = pair_diffs[cursor : cursor + count]
            flags = reread_flags[cursor : cursor + count]
            cursor += count
            weights = torch.tensor(
                [reread_weight if flag else 1.0 for flag in flags],
                dtype=chunk[0][layer_names[0]].dtype,
            )
            total_weight = float(weights.sum().item())
            total_reread += sum(flags)
            for name in layer_names:
                stacked = torch.stack([item[name] for item in chunk])
                weighted = (weights.unsqueeze(0) @ stacked).squeeze(0) / max(total_weight, 1e-8)
                grouped_vectors[name].append(self._compute_scaling(weighted))
        diff_vectors = {}
        scaling_weights = {}
        for name in layer_names:
            stacked = torch.stack(grouped_vectors[name])
            diff_vectors[name] = stacked.mean(dim=0)
            scaling_weights[name] = self._compute_scaling(diff_vectors[name])
        return DiffVectorResult(
            diff_vectors=diff_vectors,
            scaling_weights=scaling_weights,
            sample_count=len(pairs_per_question),
            pair_count=len(pair_diffs),
            reread_sample_count=total_reread,
        )

    def build(
        self,
        samples: Sequence[Sample],
        response_scorer: Callable[[str, Sample], bool],
        reread_weight: float = 0.5,
    ) -> Optional[tuple[DiffVectorResult, Dict[str, int], List[int]]]:
        pairs_data: List[tuple[str, str, str, bool]] = []
        pairs_per_question: List[int] = []
        stats = {
            "total_samples": 0,
            "samples_with_pairs": 0,
            "samples_with_reread": 0,
            "total_pairs": 0,
            "skipped_samples": 0,
        }
        for sample in samples:
            stats["total_samples"] += 1
            pairs = self._pair_rollouts(sample, response_scorer)
            if not pairs:
                stats["skipped_samples"] += 1
                continue
            stats["samples_with_pairs"] += 1
            if any(reread for _, _, reread in pairs):
                stats["samples_with_reread"] += 1
            pairs_per_question.append(len(pairs))
            for positive, negative, reread in pairs:
                pairs_data.append((sample.question, positive, negative, reread))
                stats["total_pairs"] += 1
        pair_diffs, reread_flags = self._compute_pair_diffs(pairs_data)
        diff_result = self._aggregate(pair_diffs, reread_flags, reread_weight, pairs_per_question)
        if diff_result is None:
            return None
        return diff_result, stats, self._layer_indices()


def serialize_diff_result(diff_result: DiffVectorResult, layer_indices: List[int], scaling_method: str, subject: str, stats: Dict[str, int], summary: str = "") -> Dict[str, object]:
    return {
        "subject": subject,
        "layer_indices": layer_indices,
        "scaling_method": scaling_method,
        "summary": summary,
        "stats": stats,
        "diff_vectors": {name: tensor.cpu().numpy().tolist() for name, tensor in diff_result.diff_vectors.items()},
        "scaling_weights": {name: tensor.cpu().numpy().tolist() for name, tensor in diff_result.scaling_weights.items()},
    }


def deserialize_diff_result(payload: Dict[str, object]) -> DiffVectorResult:
    diff_vectors = {name: torch.tensor(values, dtype=torch.float32) for name, values in payload["diff_vectors"].items()}
    scaling_weights = {name: torch.tensor(values, dtype=torch.float32) for name, values in payload["scaling_weights"].items()}
    stats = payload.get("stats", {})
    return DiffVectorResult(
        diff_vectors=diff_vectors,
        scaling_weights=scaling_weights,
        sample_count=int(stats.get("total_samples", len(diff_vectors))),
        pair_count=int(stats.get("total_pairs", len(diff_vectors))),
        reread_sample_count=int(stats.get("samples_with_reread", 0)),
    )
