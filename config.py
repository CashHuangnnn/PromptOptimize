"""
OSVO-specific configuration, extending ORBIT's RolloutConfig / InterventionConfig.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class OSVOConfig:
    # ------------------------------------------------------------------ #
    # Online training
    # ------------------------------------------------------------------ #
    batch_size: int = 16
    # Fraction of train_data held out permanently for rollback validation.
    val_split_ratio: float = 0.2
    # Max samples drawn from val set per rollback check (for speed).
    val_sample_size: int = 64
    # If True, only accept a vector update when val accuracy improves.
    accept_if_improves: bool = True

    # ------------------------------------------------------------------ #
    # Subject classifier  (OpenAI-compatible API endpoint)
    # ------------------------------------------------------------------ #
    classifier_base_url: str = "http://localhost:8001/v1"
    classifier_model_name: str = "Qwen3-8B"
    classifier_api_key: str = "EMPTY"
    classifier_temperature: float = 0.1
    classifier_max_tokens: int = 512

    # ------------------------------------------------------------------ #
    # BGE-M3 embedding (OpenAI-compatible embeddings endpoint)
    # ------------------------------------------------------------------ #
    bge_base_url: str = "http://localhost:10013/v1"
    bge_model_name: str = "bge-m3"
    bge_api_key: str = "EMPTY"

    # ------------------------------------------------------------------ #
    # Vector library retrieval
    # ------------------------------------------------------------------ #
    retrieval_top_k: int = 3
    retrieval_threshold: float = 0.7

    # How to merge a new DiffVectorResult with an existing entry
    # for the same subject.
    # "weighted_avg": weight by number of training samples
    # "replace":      overwrite the existing entry
    merge_strategy: str = "weighted_avg"

    # ------------------------------------------------------------------ #
    # Experiment book-keeping
    # ------------------------------------------------------------------ #
    seed: int = 42
    max_train_samples: Optional[int] = None
    log_interval: int = 10
    output_dir: str = "./results"
    library_save_path: str = "./vector_library.json"

    # ------------------------------------------------------------------ #
    # Ablation switches
    # ------------------------------------------------------------------ #
    # Disable subject-conditioning: treat all failures as one global subject.
    use_global_subject: bool = False
    # Disable ORC: use teacher-forced pairs (correct_answer vs wrong_answer).
    use_teacher_forced_pairs: bool = False
    # Disable CSS: use binary top-k masking instead of continuous scaling.
    use_binary_masking: bool = False
    # Disable incremental updates: build vectors once from all train data.
    use_one_shot: bool = False
