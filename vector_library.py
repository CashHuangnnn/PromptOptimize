"""
Vector library: stores, retrieves, and merges subject-specific steering vectors.

Design
------
Each entry maps a subject string to a serialised DiffVectorResult plus metadata.
Retrieval is similarity-based using BGE-M3 embeddings of the subject string.
The library supports snapshot / restore for rollback.

On-disk format: newline-delimited JSON (one entry per line).
"""
from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from OSVO.compat import (
    DiffVectorResult,
    InterventionConfig,
    ActivationIntervention,
)
from OSVO.utils.bge_client import BGEClient

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

@dataclass
class VectorEntry:
    """
    One entry in the vector library.

    Tensors are stored as Python lists so the entry is JSON-serialisable.
    """
    subject: str
    # Serialised DiffVectorResult fields
    diff_vectors: Dict[str, List[float]]     # layer_name -> flat list
    scaling_weights: Dict[str, List[float]]  # layer_name -> flat list
    tensor_shapes: Dict[str, List[int]]      # layer_name -> [hidden_dim]
    layer_indices: List[int]
    scaling_method: str
    # Weighting metadata for merge
    num_samples: int
    step: int
    # BGE-M3 embedding of `subject`
    subject_embedding: List[float] = field(default_factory=list)


@dataclass
class RetrievalHit:
    similarity: float
    entry: VectorEntry


# --------------------------------------------------------------------------- #
# Helpers: DiffVectorResult  ↔  VectorEntry
# --------------------------------------------------------------------------- #

def _diff_to_entry(
    subject: str,
    diff_result: DiffVectorResult,
    layer_indices: List[int],
    scaling_method: str,
    num_samples: int,
    step: int,
    subject_embedding: List[float],
) -> VectorEntry:
    diff_vecs: Dict[str, List[float]] = {}
    scale_wts: Dict[str, List[float]] = {}
    shapes: Dict[str, List[int]] = {}

    for name, tensor in diff_result.diff_vectors.items():
        t = tensor.cpu().float()
        diff_vecs[name] = t.numpy().tolist()
        shapes[name] = list(t.shape)

    for name, tensor in diff_result.scaling_weights.items():
        scale_wts[name] = tensor.cpu().float().numpy().tolist()

    return VectorEntry(
        subject=subject,
        diff_vectors=diff_vecs,
        scaling_weights=scale_wts,
        tensor_shapes=shapes,
        layer_indices=layer_indices,
        scaling_method=scaling_method,
        num_samples=num_samples,
        step=step,
        subject_embedding=subject_embedding,
    )


def _entry_to_diff(entry: VectorEntry) -> DiffVectorResult:
    diff_tensors: Dict[str, torch.Tensor] = {}
    scale_tensors: Dict[str, torch.Tensor] = {}

    for name, lst in entry.diff_vectors.items():
        diff_tensors[name] = torch.tensor(lst, dtype=torch.float32)

    for name, lst in entry.scaling_weights.items():
        scale_tensors[name] = torch.tensor(lst, dtype=torch.float32)

    return DiffVectorResult(
        diff_vectors=diff_tensors,
        scaling_weights=scale_tensors,
        sample_count=entry.num_samples,
        pair_count=entry.num_samples,
        reread_sample_count=0,
    )


# --------------------------------------------------------------------------- #
# VectorLibrary
# --------------------------------------------------------------------------- #

class VectorLibrary:
    """
    Subject-indexed library of steering vectors with BGE-based retrieval.

    Parameters
    ----------
    bge_client:         BGE embedding client.
    retrieval_top_k:    Maximum number of entries returned by retrieve().
    retrieval_threshold: Minimum cosine similarity to include an entry.
    merge_strategy:     "weighted_avg" | "replace"
    """

    def __init__(
        self,
        bge_client: BGEClient,
        retrieval_top_k: int = 3,
        retrieval_threshold: float = 0.7,
        merge_strategy: str = "weighted_avg",
    ):
        self.bge = bge_client
        self.retrieval_top_k = retrieval_top_k
        self.retrieval_threshold = retrieval_threshold
        self.merge_strategy = merge_strategy
        self.entries: List[VectorEntry] = []

    # ------------------------------------------------------------------ #
    # Write
    # ------------------------------------------------------------------ #

    def add_or_merge(
        self,
        subject: str,
        diff_result: DiffVectorResult,
        layer_indices: List[int],
        scaling_method: str,
        num_samples: int,
        step: int,
    ) -> None:
        """
        Add a new entry or merge with the existing entry for `subject`.

        The subject embedding is fetched from BGE once and cached.
        """
        subject_emb = self.bge.embed(subject)
        new_entry = _diff_to_entry(
            subject, diff_result, layer_indices, scaling_method,
            num_samples, step, subject_emb,
        )

        # Check if a sufficiently similar entry already exists
        existing_idx = self._find_existing(subject_emb)
        if existing_idx is None:
            self.entries.append(new_entry)
            logger.debug("VectorLibrary: added new entry for subject=%r", subject)
        else:
            if self.merge_strategy == "replace":
                self.entries[existing_idx] = new_entry
            else:
                self.entries[existing_idx] = self._weighted_merge(
                    self.entries[existing_idx], new_entry
                )
            logger.debug("VectorLibrary: merged entry for subject=%r", subject)

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query_subject: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[RetrievalHit]:
        """
        Return up to top_k entries whose subject is cosine-similar to
        query_subject above threshold.

        Results are sorted by descending similarity.
        """
        if not self.entries:
            return []

        k = top_k if top_k is not None else self.retrieval_top_k
        thresh = threshold if threshold is not None else self.retrieval_threshold

        query_emb = self.bge.embed(query_subject)

        hits: List[RetrievalHit] = []
        for entry in self.entries:
            if not entry.subject_embedding:
                continue
            sim = BGEClient.cosine(query_emb, entry.subject_embedding)
            if sim >= thresh:
                hits.append(RetrievalHit(similarity=sim, entry=entry))

        hits.sort(key=lambda h: h.similarity, reverse=True)
        return hits[:k]

    def build_intervention(
        self,
        model,
        intervention_config: InterventionConfig,
        hits: List[RetrievalHit],
    ) -> Optional[ActivationIntervention]:
        """
        Merge retrieved vectors (weighted by similarity) and return an
        ActivationIntervention ready to be used with a context manager.

        Returns None when hits is empty.
        """
        if not hits:
            return None

        merged_diff = self._merge_hits(hits)
        return ActivationIntervention(model, intervention_config, merged_diff)

    # ------------------------------------------------------------------ #
    # Rollback support
    # ------------------------------------------------------------------ #

    def snapshot(self) -> List[VectorEntry]:
        """Return a deep copy of the current entries list."""
        return copy.deepcopy(self.entries)

    def restore(self, saved: List[VectorEntry]) -> None:
        """Restore entries from a previously taken snapshot."""
        self.entries = saved

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for entry in self.entries:
                f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
        logger.info("VectorLibrary saved %d entries to %s", len(self.entries), path)

    def load(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            logger.warning("VectorLibrary.load: file not found: %s", path)
            return
        self.entries = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                self.entries.append(VectorEntry(**d))
        logger.info("VectorLibrary loaded %d entries from %s", len(self.entries), path)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _find_existing(self, query_emb: List[float]) -> Optional[int]:
        """
        Return the index of the entry most similar to query_emb if it
        exceeds the retrieval threshold, else None.
        """
        best_idx: Optional[int] = None
        best_sim = self.retrieval_threshold - 1e-9

        for idx, entry in enumerate(self.entries):
            if not entry.subject_embedding:
                continue
            sim = BGEClient.cosine(query_emb, entry.subject_embedding)
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        return best_idx

    @staticmethod
    def _weighted_merge(old: VectorEntry, new: VectorEntry) -> VectorEntry:
        """
        Weighted average of two entries by their num_samples counts.

        old  weight = old.num_samples
        new  weight = new.num_samples
        """
        w_old = old.num_samples
        w_new = new.num_samples
        total = w_old + w_new

        merged_diff: Dict[str, List[float]] = {}
        merged_scale: Dict[str, List[float]] = {}

        for name in old.diff_vectors:
            if name not in new.diff_vectors:
                merged_diff[name] = old.diff_vectors[name]
                merged_scale[name] = old.scaling_weights[name]
                continue
            a = torch.tensor(old.diff_vectors[name], dtype=torch.float32)
            b = torch.tensor(new.diff_vectors[name], dtype=torch.float32)
            merged = (w_old * a + w_new * b) / total
            merged_diff[name] = merged.numpy().tolist()

            # Re-compute scaling weights from merged diff
            sa = torch.tensor(old.scaling_weights[name], dtype=torch.float32)
            sb = torch.tensor(new.scaling_weights[name], dtype=torch.float32)
            merged_s = (w_old * sa + w_new * sb) / total
            merged_scale[name] = merged_s.numpy().tolist()

        return VectorEntry(
            subject=old.subject,
            diff_vectors=merged_diff,
            scaling_weights=merged_scale,
            tensor_shapes=old.tensor_shapes,
            layer_indices=old.layer_indices,
            scaling_method=old.scaling_method,
            num_samples=total,
            step=new.step,
            subject_embedding=old.subject_embedding,
        )

    @staticmethod
    def _merge_hits(hits: List[RetrievalHit]) -> DiffVectorResult:
        """
        Combine multiple retrieved entries into one DiffVectorResult,
        weighting each by its retrieval similarity score.
        """
        total_sim = sum(h.similarity for h in hits)

        layer_names = list(hits[0].entry.diff_vectors.keys())
        merged_diff: Dict[str, torch.Tensor] = {}
        merged_scale: Dict[str, torch.Tensor] = {}

        for name in layer_names:
            acc_diff = None
            acc_scale = None
            for hit in hits:
                w = hit.similarity / total_sim
                d = torch.tensor(hit.entry.diff_vectors[name], dtype=torch.float32)
                s = torch.tensor(hit.entry.scaling_weights[name], dtype=torch.float32)
                acc_diff = w * d if acc_diff is None else acc_diff + w * d
                acc_scale = w * s if acc_scale is None else acc_scale + w * s
            merged_diff[name] = acc_diff
            merged_scale[name] = acc_scale

        return DiffVectorResult(
            diff_vectors=merged_diff,
            scaling_weights=merged_scale,
            sample_count=sum(h.entry.num_samples for h in hits),
            pair_count=sum(h.entry.num_samples for h in hits),
            reread_sample_count=0,
        )
