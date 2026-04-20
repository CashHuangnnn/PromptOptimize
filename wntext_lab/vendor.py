from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPERS_ROOT = PROJECT_ROOT.parent
ORBIT_DIR = PAPERS_ROOT / "ORBIT-E014"
MNL_DIR = PAPERS_ROOT / "MistakeNotebookLearning-main"


def ensure_orbit_path() -> None:
    orbit_path = str(ORBIT_DIR)
    if orbit_path not in sys.path:
        sys.path.insert(0, orbit_path)


def ensure_mnl_path() -> None:
    mnl_path = str(MNL_DIR)
    if mnl_path not in sys.path:
        sys.path.insert(0, mnl_path)
