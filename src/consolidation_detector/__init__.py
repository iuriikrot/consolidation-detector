"""Standalone causal consolidation detector."""

__version__ = "2026.11.28"

from .api import AnalysisResult, analyze
from .io import load_csv, load_parquet

__all__ = ["AnalysisResult", "analyze", "load_csv", "load_parquet", "__version__"]
