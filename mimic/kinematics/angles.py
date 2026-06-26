"""Landmark -> joint-angle conversion.

Each finger is modelled as a serial chain of revolute joints. From the 21-point
landmark set we recover the clinically meaningful degrees of freedom:

* per-finger MCP / PIP / DIP flexion (thumb: CMC / MCP / IP),
* MCP abduction (finger spread) relative to the middle finger,
* thumb opposition (thumb-tip to little-finger-MCP proximity, a scalar 0..1).

The resulting joint vector is the common substrate for both scoring and robot
retargeting, so the two stages always agree on what "the same movement" means.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..geometry import joint_flexion, signed_angle_in_plane, to_vec, distance
from ..schemas import (
    HandCapture,
    HandFrame,
    HandLandmarkIndex as L,
    JointAngleFrame,
    JointAngleSeries,
)

# Finger -> (mcp, pip/ip, dip, tip) landmark indices. For the thumb the joints
# are CMC/MCP/IP but we keep the same 4-tuple shape (base, prox, dist, tip).
_FINGER_CHAINS = {
    "thumb": (L.THUMB_CMC, L.THUMB_MCP, L.THUMB_IP, L.THUMB_TIP),
    "index": (L.INDEX_MCP, L.INDEX_PIP, L.INDEX_DIP, L.INDEX_TIP),
    "middle": (L.MIDDLE_MCP, L.MIDDLE_PIP, L.MIDDLE_DIP, L.MIDDLE_TIP),
    "ring": (L.RING_MCP, L.RING_PIP, L.RING_DIP, L.RING_TIP),
    "pinky": (L.PINKY_MCP, L.PINKY_PIP, L.PINKY_DIP, L.PINKY_TIP),
}

# The thumb's proximal joint is the IP, others use PIP/DIP naming.
_JOINT_LABELS = {
    "thumb": ("mcp_flex", "ip_flex", "tip_flex"),
    "_default": ("mcp_flex", "pip_flex", "dip_flex"),
}


def _labels_for(finger: str):
    return _JOINT_LABELS.get(finger, _JOINT_LABELS["_default"])


def _build_joint_names() -> List[str]:
    names: List[str] = []
    for finger, _ in _FINGER_CHAINS.items():
        for lbl in _labels_for(finger):
            names.append(f"{finger}_{lbl}")
    # Abduction for the four fingers (thumb abduction is folded into opposition).
    for finger in ("index", "middle", "ring", "pinky"):
        names.append(f"{finger}_abd")
    names.append("thumb_opposition")
    return names


#: Ordered list of every joint name the kinematics stage emits.
JOINT_NAMES: List[str] = _build_joint_names()


def frame_to_joint_angles(frame: HandFrame) -> Dict[str, float]:
    """Compute all joint angles (radians) for a single frame."""
    pts = {idx: to_vec(frame.landmarks[int(idx)]) for idx in HandLandmarkIndex_all()}
    wrist = pts[L.WRIST]
    angles: Dict[str, float] = {}

    for finger, (base, prox, dist_j, tip) in _FINGER_CHAINS.items():
        labels = _labels_for(finger)
        # Flexion at base joint uses the wrist as the parent reference.
        angles[f"{finger}_{labels[0]}"] = joint_flexion(wrist, pts[base], pts[prox])
        angles[f"{finger}_{labels[1]}"] = joint_flexion(pts[base], pts[prox], pts[dist_j])
        angles[f"{finger}_{labels[2]}"] = joint_flexion(pts[prox], pts[dist_j], pts[tip])

    # Abduction: signed angle of each finger's proximal bone away from the
    # middle finger's proximal bone, measured about the palm normal.
    palm_normal = _palm_normal(pts)
    middle_dir = pts[L.MIDDLE_PIP] - pts[L.MIDDLE_MCP]
    for finger, base, prox in (
        ("index", L.INDEX_MCP, L.INDEX_PIP),
        ("middle", L.MIDDLE_MCP, L.MIDDLE_PIP),
        ("ring", L.RING_MCP, L.RING_PIP),
        ("pinky", L.PINKY_MCP, L.PINKY_PIP),
    ):
        finger_dir = pts[prox] - pts[base]
        angles[f"{finger}_abd"] = signed_angle_in_plane(
            middle_dir, finger_dir, palm_normal
        )

    # Thumb opposition: normalised by hand scale so it is roughly 0 (open) to
    # 1 (thumb tip touching the little-finger base).
    hand_scale = distance(wrist, pts[L.MIDDLE_MCP]) + 1e-9
    opp_dist = distance(pts[L.THUMB_TIP], pts[L.PINKY_MCP])
    angles["thumb_opposition"] = float(np.clip(1.0 - opp_dist / (2.0 * hand_scale), 0.0, 1.0))

    return angles


def _palm_normal(pts: Dict) -> np.ndarray:
    """Estimate the palm-plane normal from wrist + index/pinky MCP triangle."""
    v1 = pts[L.INDEX_MCP] - pts[L.WRIST]
    v2 = pts[L.PINKY_MCP] - pts[L.WRIST]
    n = np.cross(v1, v2)
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])


def HandLandmarkIndex_all():
    """All 21 landmark indices (helper kept module-local for clarity)."""
    return list(L)


def capture_to_joint_angles(capture: HandCapture) -> JointAngleSeries:
    """Convert a whole :class:`HandCapture` into a joint-angle time series."""
    frames = [
        JointAngleFrame(timestamp=f.timestamp, angles=frame_to_joint_angles(f))
        for f in capture.frames
    ]
    return JointAngleSeries(joint_names=JOINT_NAMES, frames=frames, fps=capture.fps)
