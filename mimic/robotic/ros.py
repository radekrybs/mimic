"""Serialise a :class:`JointTrajectory` to ROS-compatible JSON.

The output matches the ``trajectory_msgs/JointTrajectory`` message so it can be
published directly (e.g. via ``rosbridge`` or ``ros2 topic pub``) to drive a
robot hand controller. Time is expressed as the standard ``sec`` / ``nanosec``
``builtin_interfaces/Duration`` split.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid a runtime import cycle with schemas
    from ..schemas import JointTrajectory


def _split_duration(seconds: float) -> dict:
    sec = int(seconds)
    nanosec = int(round((seconds - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return {"sec": sec, "nanosec": nanosec}


def to_ros_joint_trajectory(traj: "JointTrajectory") -> dict:
    """Return a ``trajectory_msgs/JointTrajectory`` JSON dict."""
    return {
        "header": {
            "stamp": {"sec": 0, "nanosec": 0},
            "frame_id": traj.hand_model,
        },
        "joint_names": list(traj.joint_names),
        "points": [
            {
                "positions": list(p.positions),
                "velocities": list(p.velocities) if p.velocities is not None else [],
                "accelerations": [],
                "effort": [],
                "time_from_start": _split_duration(p.time_from_start),
            }
            for p in traj.points
        ],
    }
