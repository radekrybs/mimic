"""Synthetic hand-capture generator.

Produces physically plausible 21-landmark motion for each standard task without
any camera. Used for demos, deterministic tests, and to manufacture a *target*
that a robot can be asked to mimic. A small, reproducible noise term emulates
sensor jitter and physiological tremor so the scorer has something to measure.
"""

from __future__ import annotations

import math
from typing import List

import numpy as np

from ..schemas import HandCapture, HandFrame, Landmark, Handedness


# A neutral, slightly-open right hand in a wrist-relative frame (metres-ish).
# Order matches HandLandmarkIndex (0..20).
_REST_POSE = np.array(
    [
        [0.00, 0.00, 0.00],   # wrist
        [0.02, 0.03, 0.00],   # thumb cmc
        [0.04, 0.06, 0.00],   # thumb mcp
        [0.06, 0.08, 0.00],   # thumb ip
        [0.08, 0.10, 0.00],   # thumb tip
        [0.02, 0.08, 0.00],   # index mcp
        [0.025, 0.13, 0.00],  # index pip
        [0.03, 0.16, 0.00],   # index dip
        [0.032, 0.18, 0.00],  # index tip
        [0.00, 0.085, 0.00],  # middle mcp
        [0.00, 0.14, 0.00],   # middle pip
        [0.00, 0.175, 0.00],  # middle dip
        [0.00, 0.20, 0.00],   # middle tip
        [-0.02, 0.08, 0.00],  # ring mcp
        [-0.025, 0.13, 0.00], # ring pip
        [-0.03, 0.16, 0.00],  # ring dip
        [-0.032, 0.18, 0.00], # ring tip
        [-0.04, 0.07, 0.00],  # pinky mcp
        [-0.05, 0.11, 0.00],  # pinky pip
        [-0.055, 0.14, 0.00], # pinky dip
        [-0.06, 0.16, 0.00],  # pinky tip
    ],
    dtype=float,
)

# Landmark indices grouped per finger (mcp, pip, dip, tip).
_FINGERS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20],
}


def _curl_finger(pose: np.ndarray, finger: str, amount: float) -> None:
    """Curl a finger in place by rotating its joints about the wrist x-axis.

    ``amount`` in ``[0, 1]`` interpolates from extended to fully flexed. Applied
    as a progressive bend so distal joints curl more, mimicking real flexion.
    """
    idxs = _FINGERS[finger]
    mcp = pose[idxs[0]].copy()
    accumulated = 0.0
    prev = mcp
    for k, li in enumerate(idxs[1:], start=1):
        seg = pose[li] - pose[idxs[k - 1]]
        accumulated += amount * (0.6 + 0.2 * k)  # distal joints bend more
        ang = accumulated
        # Rotate the segment about the x-axis (flexion toward the palm: -z, -y).
        rot = np.array(
            [
                [1, 0, 0],
                [0, math.cos(ang), -math.sin(ang)],
                [0, math.sin(ang), math.cos(ang)],
            ]
        )
        new_seg = rot @ seg
        pose[li] = prev + new_seg
        prev = pose[li]


def _frame_pose(task: str, t: float, period: float) -> np.ndarray:
    pose = _REST_POSE.copy()
    phase = 0.5 - 0.5 * math.cos(2 * math.pi * t / period)  # 0..1..0 smooth

    if task in ("tapping",):
        _curl_finger(pose, "index", 0.9 * phase)
    elif task == "pinch":
        _curl_finger(pose, "index", 0.5 * phase)
        _curl_finger(pose, "thumb", 0.6 * phase)
    elif task == "grasp":
        for f in ("index", "middle", "ring", "pinky"):
            _curl_finger(pose, f, phase)
        _curl_finger(pose, "thumb", 0.7 * phase)
    else:
        _curl_finger(pose, "index", 0.7 * phase)
    return pose


def synthesize_capture(
    task: str = "grasp",
    fps: float = 30.0,
    duration: float = 4.0,
    tremor: float = 0.0,
    seed: int = 0,
    handedness: Handedness = Handedness.RIGHT,
    task_id: str | None = None,
) -> HandCapture:
    """Generate a synthetic :class:`HandCapture`.

    Parameters
    ----------
    task: one of ``tapping``, ``pinch``, ``grasp`` (motion archetype).
    tremor: amplitude of injected 8 Hz tremor + jitter (metres). 0 = pristine.
    seed: RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    n = max(2, int(round(fps * duration)))
    period = max(0.4, duration / 3.0)  # ~3 cycles over the capture
    frames: List[HandFrame] = []

    for i in range(n):
        t = i / fps
        pose = _frame_pose(task, t, period)
        if tremor > 0:
            pose = pose + tremor * math.sin(2 * math.pi * 8.0 * t)
            pose = pose + rng.normal(0, tremor * 0.3, size=pose.shape)
        landmarks = [Landmark(x=p[0], y=p[1], z=p[2]) for p in pose]
        frames.append(HandFrame(timestamp=t, landmarks=landmarks))

    return HandCapture(
        subject_id="synthetic",
        handedness=handedness,
        task_id=task_id or task,
        fps=fps,
        frames=frames,
        source="synthetic",
        notes=f"Synthetic '{task}' capture (tremor={tremor}).",
    )
