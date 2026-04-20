from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional

import torch

from .hashing_embedder import HashingEmbedder
from .schemas import RetrievalHit, TextNoteEntry, VectorEntry
from .steering import ActivationIntervention, DiffVectorResult, SteeringConfig, deserialize_diff_result


class TextMemory:
    def __init__(self, embedder: HashingEmbedder):
        self.embedder = embedder
        self.entries: List[TextNoteEntry] = []

    def clone(self) -> "TextMemory":
        other = TextMemory(self.embedder)
        other.entries = deepcopy(self.entries)
        return other

    def add_entry(self, subject: str, note: str, metadata: Optional[Dict[str, object]] = None) -> None:
        if not note.strip():
            return
        self.entries.append(
            TextNoteEntry(
                subject=subject,
                note=note.strip(),
                embedding=self.embedder.embed(subject),
                metadata=metadata or {},
            )
        )

    def retrieve(self, query: str, top_k: int, threshold: float) -> List[RetrievalHit]:
        query_embedding = self.embedder.embed(query)
        hits: List[RetrievalHit] = []
        for entry in self.entries:
            similarity = self.embedder.cosine(query_embedding, entry.embedding)
            if similarity >= threshold:
                hits.append(RetrievalHit(similarity=similarity, payload=entry))
        hits.sort(key=lambda item: item.similarity, reverse=True)
        return hits[:top_k]

    def build_prompt(self, hits: List[RetrievalHit], base_system_prompt: str = "") -> str:
        sections: List[str] = []
        if base_system_prompt.strip():
            sections.append(base_system_prompt.strip())
        if hits:
            sections.extend(
                [
                    "The following retrieved mistake notes may or may not apply.",
                    "Before using any note, decide whether it is applicable, partially applicable, or irrelevant.",
                ]
            )
            for hit in hits:
                entry: TextNoteEntry = hit.payload
                sections.append(f"## Subject: {entry.subject}")
                sections.append(f"- {entry.note}")
        return "\n\n".join(sections).strip()

    def export(self) -> List[Dict[str, object]]:
        return [
            {
                "subject": entry.subject,
                "note": entry.note,
                "embedding": entry.embedding,
                "metadata": entry.metadata,
            }
            for entry in self.entries
        ]


class VectorMemory:
    def __init__(self, embedder: HashingEmbedder):
        self.embedder = embedder
        self.entries: List[VectorEntry] = []

    def clone(self) -> "VectorMemory":
        other = VectorMemory(self.embedder)
        other.entries = deepcopy(self.entries)
        return other

    def add_entry(self, payload: Dict[str, object], metadata: Optional[Dict[str, object]] = None) -> None:
        self.entries.append(
            VectorEntry(
                subject=str(payload["subject"]),
                diff_vectors=payload["diff_vectors"],
                scaling_weights=payload["scaling_weights"],
                layer_indices=list(payload["layer_indices"]),
                scaling_method=str(payload["scaling_method"]),
                stats=dict(payload.get("stats", {})),
                embedding=self.embedder.embed(str(payload["subject"])),
                summary=str(payload.get("summary", "")),
                metadata=metadata or {},
            )
        )

    def retrieve(self, query: str, top_k: int, threshold: float) -> List[RetrievalHit]:
        query_embedding = self.embedder.embed(query)
        hits: List[RetrievalHit] = []
        for entry in self.entries:
            similarity = self.embedder.cosine(query_embedding, entry.embedding)
            if similarity >= threshold:
                hits.append(RetrievalHit(similarity=similarity, payload=entry))
        hits.sort(key=lambda item: item.similarity, reverse=True)
        return hits[:top_k]

    def _recompute_scaling(self, vector: torch.Tensor, method: str) -> torch.Tensor:
        eps = 1e-8
        if method == "l2_norm":
            return vector / torch.clamp(torch.norm(vector, p=2), min=eps)
        if method == "softmax":
            weights = torch.softmax(torch.abs(vector), dim=-1)
            return weights * torch.sign(vector) * vector.shape[-1]
        if method == "none":
            return vector
        return vector / torch.clamp(torch.max(torch.abs(vector)), min=eps)

    def merge_hits(self, hits: List[RetrievalHit]) -> Optional[tuple[DiffVectorResult, List[int], str]]:
        if not hits:
            return None
        scaling_method = hits[0].payload.scaling_method
        layer_indices = hits[0].payload.layer_indices
        layer_names = list(hits[0].payload.diff_vectors.keys())
        total_weight = sum(hit.similarity for hit in hits)
        if total_weight <= 0:
            return None
        merged_diffs: Dict[str, torch.Tensor] = {}
        merged_scaling: Dict[str, torch.Tensor] = {}
        for layer in layer_names:
            accumulator = None
            for hit in hits:
                entry: VectorEntry = hit.payload
                tensor = torch.tensor(entry.diff_vectors[layer], dtype=torch.float32)
                weighted = hit.similarity * tensor
                accumulator = weighted if accumulator is None else accumulator + weighted
            merged = accumulator / total_weight
            merged_diffs[layer] = merged
            merged_scaling[layer] = self._recompute_scaling(merged, scaling_method)
        diff_result = DiffVectorResult(
            diff_vectors=merged_diffs,
            scaling_weights=merged_scaling,
            sample_count=len(hits),
            pair_count=len(hits),
            reread_sample_count=0,
        )
        return diff_result, layer_indices, scaling_method

    def build_intervention(self, model, steering_config: SteeringConfig, hits: List[RetrievalHit]) -> Optional[ActivationIntervention]:
        merged = self.merge_hits(hits)
        if merged is None:
            return None
        diff_result, _, _ = merged
        return ActivationIntervention(model, steering_config, diff_result)

    def export(self) -> List[Dict[str, object]]:
        return [
            {
                "subject": entry.subject,
                "diff_vectors": entry.diff_vectors,
                "scaling_weights": entry.scaling_weights,
                "layer_indices": entry.layer_indices,
                "scaling_method": entry.scaling_method,
                "stats": entry.stats,
                "summary": entry.summary,
                "embedding": entry.embedding,
                "metadata": entry.metadata,
            }
            for entry in self.entries
        ]
