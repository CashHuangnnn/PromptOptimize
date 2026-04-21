"""
OSVO: Online Subject-conditioned Vector Optimisation

A prompt-optimisation framework that replaces text-based knowledge with
steering vectors, eliminating context-explosion and context-collapse.

Core modules
------------
config          OSVOConfig dataclass
compat          ORBIT import shim
subject_classifier  SubjectClassifier
vector_library  VectorLibrary (BGE retrieval + weighted merge + rollback)
online_trainer  OnlineTrainer (the main algorithm)
evaluate        Evaluation utilities and ExperimentResult

Quick start
-----------
from osvo.compat import ModelWrapper, ExperimentConfig, RolloutConfig, InterventionConfig
from osvo.config import OSVOConfig
from osvo.online_trainer import OnlineTrainer
from osvo.evaluate import run_experiment
"""
