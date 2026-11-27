"""Standalone final v12 consolidation detector."""

__version__ = "12.0.0"

from .api import AnalysisResult, analyze
from .io import load_csv, load_parquet

__all__ = ["AnalysisResult", "analyze", "load_csv", "load_parquet", "__version__"]
