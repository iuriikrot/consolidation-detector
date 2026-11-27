"""Consolidation blocks with separate historical boundaries and detection clocks."""

from ._version import __version__

from .api import AnalysisResult, analyze
from .io import load_csv, load_parquet

__all__ = ["AnalysisResult", "analyze", "load_csv", "load_parquet", "__version__"]
