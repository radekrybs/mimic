"""Retargeting: human joint angles -> robot joint trajectory.

For each robot joint we read its ``source`` human DOF, apply a linear gain, and
clamp to the joint's mechanical limits. Velocities are estimated by finite
difference so the output is directly executable as a ROS ``JointTrajectory``.

Because both the scorer and the retargeter consume the *same* joint-angle
series, a robot replaying the output trajectory can be re-captured and re-scored
to measure mimicry fidelity (see :func:`mimic.robotic.retarget.fidelity`).
"""

from __future__ import annotations

from typing import Optional, List

import numpy as np

from ..schemas import JointAngleSeries, JointTrajectory, TrajectoryPoint, HandCapture
from ..kinematics import capture_to_joint_angles
from .model import RobotHandModel, GENERIC_HAND


def retarget_joint_series(
    series: JointAngleSeries, hand: RobotHandModel = GENERIC_HAND
) -> JointTrajectory:
    """Map a human joint-angle series onto ``hand`` and return a trajectory."""
    timestamps = series.timestamps()
    t0 = timestamps[0] if timestamps else 0.0

    # Pre-extract every source column once.
    source_cols = {
        j.source: np.asarray(series.column(j.source), dtype=float) for j in hand.joints
    }

    n = len(series.frames)
    positions = np.zeros((n, len(hand.joints)))
    for col_i, joint in enumerate(hand.joints):
        raw = source_cols[joint.source] * joint.gain
        positions[:, col_i] = [joint.clamp(v) for v in raw]

    fs = series.fps if series.fps > 0 else 30.0
    if n >= 2:
        velocities = np.gradient(positions, 1.0 / fs, axis=0)
    else:
        velocities = np.zeros_like(positions)

    points: List[TrajectoryPoint] = []
    for i in range(n):
        points.append(
            TrajectoryPoint(
                time_from_start=float(timestamps[i] - t0),
                positions=positions[i].tolist(),
                velocities=velocities[i].tolist(),
            )
        )

    return JointTrajectory(
        hand_model=hand.name,
        joint_names=hand.joint_names,
        points=points,
    )


def retarget_capture(
    capture: HandCapture, hand: RobotHandModel = GENERIC_HAND
) -> JointTrajectory:
    """End-to-end: capture -> joint angles -> robot trajectory."""
    series = capture_to_joint_angles(capture)
    return retarget_joint_series(series, hand=hand)


def fidelity(reference: JointTrajectory, executed: JointTrajectory) -> float:
    """Mimicry fidelity in ``[0, 100]`` between a target and an executed run.

    Computes the per-joint RMSE (radians) over the common joints/length and maps
    it through a soft exponential so that 0 rad error = 100 and ~0.5 rad mean
    error ≈ 37.
    """
    common = [j for j in reference.joint_names if j in executed.joint_names]
    if not common:
        return 0.0
    ref_idx = [reference.joint_names.index(j) for j in common]
    exe_idx = [executed.joint_names.index(j) for j in common]
    n = min(len(reference.points), len(executed.points))
    if n == 0:
        return 0.0
    ref = np.array([[reference.points[i].positions[k] for k in ref_idx] for i in range(n)])
    exe = np.array([[executed.points[i].positions[k] for k in exe_idx] for i in range(n)])
    rmse = float(np.sqrt(np.mean((ref - exe) ** 2)))
    return float(100.0 * np.exp(-2.0 * rmse))
