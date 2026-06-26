"""Scoring: turn a joint-angle time series into a MIMIC validation report."""

from .engine import score_capture, score_joint_series
from . import metrics

__all__ = ["score_capture", "score_joint_series", "metrics"]
