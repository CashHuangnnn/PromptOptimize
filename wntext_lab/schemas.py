from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Sample:
    sample_id: str
    question: str
    answer: str
    wrong_answer: str = ""
    subject: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TextNoteEntry:
    subject: str
    note: str
    embedding: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VectorEntry:
    subject: str
    diff_vectors: Dict[str, List[float]]
    scaling_weights: Dict[str, List[float]]
    layer_indices: List[int]
    scaling_method: str
    stats: Dict[str, Any]
    embedding: List[float]
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalHit:
    similarity: float
    payload: Any
