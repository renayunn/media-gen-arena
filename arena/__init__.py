"""Media Generation Preference Arena.

An end-to-end benchmarking pipeline for image and video generation models:
standardized prompt execution, blind pairwise human preference collection,
and Bradley-Terry ratings with bootstrap confidence intervals.
"""

__version__ = "0.1.0"

from .config import ModelSpec, RunConfig
from .prompts import Prompt, load_prompts
from .ratings import Comparison, RatingTable, bootstrap_ci, fit_bradley_terry
from .storage import Artifact, RunStore
from .study import PairItem, StudyStore, build_pairs, votes_to_comparisons

__all__ = [
    "__version__",
    "Artifact",
    "Comparison",
    "ModelSpec",
    "PairItem",
    "Prompt",
    "RatingTable",
    "RunConfig",
    "RunStore",
    "StudyStore",
    "bootstrap_ci",
    "build_pairs",
    "fit_bradley_terry",
    "load_prompts",
    "votes_to_comparisons",
]
