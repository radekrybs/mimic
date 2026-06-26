"""Pydantic data contracts for the MIMIC pipeline.

The canonical input is a :class:`HandCapture` — a time series of hand landmark
frames using the 21-point topology popularised by MediaPipe Hands. Keeping a
single source-agnostic format means a webcam, a data glove, or a marker-based
mocap rig can all feed the same scoring and retargeting code.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# Landmark topology (MediaPipe Hands, 21 points)
# --------------------------------------------------------------------------- #
class HandLandmarkIndex(int, Enum):
    """Canonical index for each of the 21 hand landmarks."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


class Handedness(str, Enum):
    LEFT = "left"
    RIGHT = "right"


class Landmark(BaseModel):
    """A single 3D landmark.

    Coordinates are in metres in a wrist-relative frame once normalised, but on
    ingest they may be in normalised image space (x, y in ``[0, 1]``, z a
    relative depth). The :mod:`mimic.kinematics` stage is scale-invariant for
    angle computation, so either convention works.
    """

    x: float
    y: float
    z: float = 0.0
    visibility: float = Field(1.0, ge=0.0, le=1.0)


class HandFrame(BaseModel):
    """All 21 landmarks for one timestamp."""

    timestamp: float = Field(..., description="Seconds from start of capture.")
    landmarks: List[Landmark]

    @field_validator("landmarks")
    @classmethod
    def _exactly_21(cls, v: List[Landmark]) -> List[Landmark]:
        if len(v) != 21:
            raise ValueError(
                f"A hand frame must contain exactly 21 landmarks, got {len(v)}."
            )
        return v

    def landmark(self, idx: HandLandmarkIndex) -> Landmark:
        return self.landmarks[int(idx)]


class HandCapture(BaseModel):
    """A complete recording of a hand performing a task."""

    subject_id: Optional[str] = None
    handedness: Handedness = Handedness.RIGHT
    task_id: Optional[str] = Field(
        None, description="Identifier of the standard task being performed."
    )
    fps: float = Field(30.0, gt=0, description="Nominal frames per second.")
    frames: List[HandFrame] = Field(default_factory=list)
    source: str = Field("unknown", description="e.g. 'webcam', 'glove', 'synthetic'.")
    notes: Optional[str] = None

    @property
    def duration(self) -> float:
        if not self.frames:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp

    def timestamps(self) -> List[float]:
        return [f.timestamp for f in self.frames]


# --------------------------------------------------------------------------- #
# Joint-space representation
# --------------------------------------------------------------------------- #
class JointAngleFrame(BaseModel):
    """Joint flexion/abduction angles (radians) for one timestamp.

    Keys are joint names such as ``index_mcp_flex`` or ``thumb_opposition``.
    """

    timestamp: float
    angles: Dict[str, float]


class JointAngleSeries(BaseModel):
    """Time series of joint angles derived from a :class:`HandCapture`."""

    joint_names: List[str]
    frames: List[JointAngleFrame]
    fps: float = 30.0

    def column(self, joint: str) -> List[float]:
        return [f.angles.get(joint, 0.0) for f in self.frames]

    def timestamps(self) -> List[float]:
        return [f.timestamp for f in self.frames]


# --------------------------------------------------------------------------- #
# Robot output
# --------------------------------------------------------------------------- #
class TrajectoryPoint(BaseModel):
    """One waypoint of a robot joint trajectory."""

    time_from_start: float = Field(..., description="Seconds from trajectory start.")
    positions: List[float] = Field(..., description="Joint positions (radians).")
    velocities: Optional[List[float]] = None


class JointTrajectory(BaseModel):
    """A robot-executable trajectory, ROS ``JointTrajectory``-compatible."""

    hand_model: str = Field(..., description="Name of the target robot hand model.")
    joint_names: List[str]
    points: List[TrajectoryPoint]

    def to_ros_msg(self) -> dict:
        """Serialise to a ``trajectory_msgs/JointTrajectory`` JSON dict."""
        from .robotic.ros import to_ros_joint_trajectory

        return to_ros_joint_trajectory(self)


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
class MetricScore(BaseModel):
    """Score for a single agility/performance metric."""

    name: str
    raw_value: float = Field(..., description="Raw measured value in native units.")
    unit: str = ""
    normalized: float = Field(
        ..., ge=0.0, le=100.0, description="0–100 where 100 = healthy human reference."
    )
    description: str = ""


class ScoreReport(BaseModel):
    """The MIMIC validation report for one capture."""

    task_id: Optional[str] = None
    overall_score: float = Field(..., ge=0.0, le=100.0)
    grade: str = Field(..., description="Letter grade A–F for quick interpretation.")
    metrics: List[MetricScore]
    n_frames: int = 0
    duration: float = 0.0

    def metric(self, name: str) -> Optional[MetricScore]:
        return next((m for m in self.metrics if m.name == name), None)
