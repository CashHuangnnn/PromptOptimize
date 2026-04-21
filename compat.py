"""
Compatibility shim: adds ORBIT-E014 to sys.path and re-exports its modules.

All OSVO modules should import ORBIT components via this file so that
the path setup happens in one place.
"""
import sys
import os

_ORBIT_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "ORBIT-E014")
)
if _ORBIT_PATH not in sys.path:
    sys.path.insert(0, _ORBIT_PATH)

from config import (                           # noqa: E402
    RolloutConfig,
    InterventionConfig,
    ExperimentConfig,
    LayerScope,
    ModelType,
)
from steering.rollout import (                 # noqa: E402
    RolloutGenerator,
    RolloutResult,
    ContrastivePair,
)
from steering.diff_vector import (             # noqa: E402
    ContinuousDiffCalculator,
    DiffVectorResult,
)
from steering.intervention import ActivationIntervention  # noqa: E402
from models.wrapper import ModelWrapper        # noqa: E402
from data.loader import DatasetLoader          # noqa: E402
from utils.metrics import (                    # noqa: E402
    compute_accuracy,
    normalize_answer,
    is_ifeval_reference,
    compute_ifeval_accuracy,
)

__all__ = [
    "RolloutConfig", "InterventionConfig", "ExperimentConfig",
    "LayerScope", "ModelType",
    "RolloutGenerator", "RolloutResult", "ContrastivePair",
    "ContinuousDiffCalculator", "DiffVectorResult",
    "ActivationIntervention",
    "ModelWrapper",
    "DatasetLoader",
    "compute_accuracy", "normalize_answer",
    "is_ifeval_reference", "compute_ifeval_accuracy",
]
