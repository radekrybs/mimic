"""Scoring engine: aggregate raw metrics into a normalised MIMIC report.

Two design choices make the score a meaningful *standard* rather than an ad-hoc
number:

1. **Active-joint aggregation.** Metrics are computed only over the joints that
   actually move during the task (excursion above 25% of the peak). A selective
   task such as finger tapping is therefore not diluted by the static fingers.

2. **Task-weighted overall.** Each standard task declares the metrics it is
   designed to probe (``primary_metrics``). Those get double weight in the
   overall score, so a power grasp is not punished for low finger-independence
   (which it is not meant to exercise) while an individuation task is.

Raw values are mapped onto 0–100 where **100 = healthy adult human reference**.
The reference bands are centralised and explicit so the standard can be
versioned and re-calibrated against a real normative cohort.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..schemas import JointAngleSeries, HandCapture, ScoreReport, MetricScore
from ..kinematics import capture_to_joint_angles
from . import metrics


# Reference bands: (value_at_0, value_at_100). Linear ramp + clamp between them.
# Calibrated against a healthy-reference profile; replace with cohort norms in
# a clinical deployment.
_REFERENCE = {
    "range_of_motion": (0.10, 0.55),   # rad, active-joint mean excursion
    "peak_velocity": (0.5, 5.0),       # rad/s
    "smoothness": (-7.0, -3.5),        # SPARC (less negative = smoother)
    "independence": (0.25, 0.95),      # ratio
    "tremor": (0.25, 0.0),             # power ratio (inverted: less is better)
}

_GRADE_BANDS = [(90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F")]

# Map metric name -> the reference key used to normalise it.
_METRIC_TO_REF = {
    "range_of_motion": "range_of_motion",
    "peak_velocity": "peak_velocity",
    "smoothness": "smoothness",
    "independence": "independence",
    "tremor": "tremor",
}


def _normalize(key: str, value: float) -> float:
    lo, hi = _REFERENCE[key]
    if hi == lo:
        return 50.0
    frac = (value - lo) / (hi - lo)
    return float(np.clip(frac, 0.0, 1.0) * 100.0)


def _grade(score: float) -> str:
    for threshold, letter in _GRADE_BANDS:
        if score >= threshold:
            return letter
    return "F"


def _active_columns(columns: Dict[str, np.ndarray], keys: List[str]) -> List[np.ndarray]:
    """Return the joint columns that actually move during the task."""
    cols = [columns[k] for k in keys]
    roms = np.array([np.ptp(c) if c.size else 0.0 for c in cols])
    if roms.size == 0 or roms.max() <= 1e-9:
        return [np.zeros(2)]
    thr = max(roms.max() * 0.25, 1e-6)
    active = [c for c, r in zip(cols, roms) if r >= thr]
    return active or [np.zeros(2)]


def _primary_metrics_for(task_id: str | None) -> set[str]:
    if not task_id:
        return set()
    try:
        from ..tasks import get_task

        return set(get_task(task_id).primary_metrics)
    except Exception:
        return set()


def score_joint_series(series: JointAngleSeries, task_id: str | None = None) -> ScoreReport:
    """Score a joint-angle time series against the MIMIC reference bands."""
    fs = series.fps
    dt = 1.0 / fs if fs > 0 else 1.0 / 30.0

    columns: Dict[str, np.ndarray] = {
        name: np.asarray(series.column(name), dtype=float) for name in series.joint_names
    }
    flex_keys = [n for n in series.joint_names if n.endswith("_flex")]
    active = _active_columns(columns, flex_keys) if flex_keys else [np.zeros(2)]

    rom = float(np.mean([metrics.range_of_motion(c) for c in active]))
    pvel = float(np.max([metrics.peak_angular_velocity(c, dt) for c in active]))
    smooth_vals = [metrics.movement_smoothness(c, fs) for c in active]
    smooth_vals = [s for s in smooth_vals if s != 0.0] or [_REFERENCE["smoothness"][0]]
    smooth = float(np.mean(smooth_vals))
    indep = metrics.finger_independence(columns, dt)
    tremor = float(np.mean([metrics.tremor_power_ratio(c, fs) for c in active]))

    metric_scores = [
        MetricScore(
            name="range_of_motion", raw_value=rom, unit="rad",
            normalized=_normalize("range_of_motion", rom),
            description="Mean peak-to-peak flexion excursion across active finger joints.",
        ),
        MetricScore(
            name="peak_velocity", raw_value=pvel, unit="rad/s",
            normalized=_normalize("peak_velocity", pvel),
            description="Fastest joint rotation achieved during the task.",
        ),
        MetricScore(
            name="smoothness", raw_value=smooth, unit="SPARC",
            normalized=_normalize("smoothness", smooth),
            description="Spectral-arc-length smoothness of the joint-angle signal.",
        ),
        MetricScore(
            name="independence", raw_value=indep, unit="ratio",
            normalized=_normalize("independence", indep),
            description="Degree of individuated (non-enslaved) finger control.",
        ),
        MetricScore(
            name="tremor", raw_value=tremor, unit="power ratio",
            normalized=_normalize("tremor", tremor),
            description="Spectral power in the 4–12 Hz physiological tremor band (lower is better).",
        ),
    ]

    # Task-weighted overall: a task's primary metrics count double.
    primary = _primary_metrics_for(task_id)
    weights = [2.0 if m.name in primary else 1.0 for m in metric_scores]
    overall = float(np.average([m.normalized for m in metric_scores], weights=weights))

    return ScoreReport(
        task_id=task_id,
        overall_score=overall,
        grade=_grade(overall),
        metrics=metric_scores,
        n_frames=len(series.frames),
        duration=(series.timestamps()[-1] - series.timestamps()[0]) if series.frames else 0.0,
    )


def score_capture(capture: HandCapture) -> ScoreReport:
    """End-to-end: capture -> joint angles -> scored report."""
    series = capture_to_joint_angles(capture)
    return score_joint_series(series, task_id=capture.task_id)
