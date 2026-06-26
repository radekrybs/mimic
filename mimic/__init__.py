"""MIMIC — a hand-function validation standard for robotic hands.

MIMIC captures a human hand performing a task, scores it against a battery of
agility / performance metrics, and retargets the motion into a robot-executable
joint trajectory so a robotic hand can *mimic* the human movement.

The package is organised as a pipeline:

    capture  ->  kinematics  ->  scoring   ->  robotic
    (video)      (joint        (validation    (retargeting to a
                  angles)        metrics)       robot hand + ROS/URDF)

The canonical exchange format is :class:`mimic.schemas.HandCapture`: a
time series of 21-point hand landmarks. Every stage consumes or produces it,
so the vision front-end is fully swappable.
"""

from .version import __version__
from .schemas import (
    HandCapture,
    HandFrame,
    Landmark,
    JointAngleFrame,
    JointTrajectory,
    TrajectoryPoint,
    ScoreReport,
    MetricScore,
)
from .pipeline import MimicPipeline

__all__ = [
    "__version__",
    "HandCapture",
    "HandFrame",
    "Landmark",
    "JointAngleFrame",
    "JointTrajectory",
    "TrajectoryPoint",
    "ScoreReport",
    "MetricScore",
    "MimicPipeline",
]
