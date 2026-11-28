"""Optional, causal consolidation chart rendering (requires the ``app`` extra).

Import individual helpers from this module after installing the app extra.
"""

from .chart import compose_view, crop_view, project_case
from .traffic import build_traffic
from .candidates import build_candidates
from .traffic_chart import (interactive_traffic_chart, render_traffic_chart,
                            render_traffic_timeline)
from .observation import observation_summary
from .coverage_chart import annotate_coverage, coverage_markers

__all__ = ["compose_view", "crop_view", "project_case", "build_traffic", "build_candidates",
           "interactive_traffic_chart", "render_traffic_chart", "render_traffic_timeline",
           "observation_summary", "annotate_coverage", "coverage_markers"]
