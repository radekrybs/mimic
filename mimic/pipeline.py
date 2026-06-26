"""The end-to-end MIMIC pipeline.

A thin orchestrator over the four stages so callers (the API, the CLI, notebooks)
have one obvious entry point:

    capture  ->  score  ->  retarget  ->  (optional) fidelity check

The pipeline never *requires* a camera: it accepts any :class:`HandCapture`,
whatever produced it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .schemas import HandCapture, ScoreReport, JointTrajectory
from .kinematics import capture_to_joint_angles
from .scoring import score_joint_series
from .robotic import retarget_joint_series, GENERIC_HAND
from .robotic.model import RobotHandModel
from .robotic.retarget import fidelity


@dataclass
class MimicResult:
    """Everything the pipeline produces for one capture."""

    report: ScoreReport
    trajectory: JointTrajectory
    capture: HandCapture

    def summary(self) -> str:
        lines = [
            f"Task: {self.report.task_id or 'n/a'}",
            f"Overall MIMIC score: {self.report.overall_score:.1f}/100  (grade {self.report.grade})",
            f"Frames: {self.report.n_frames}   Duration: {self.report.duration:.2f}s",
            "Metrics:",
        ]
        for m in self.report.metrics:
            lines.append(
                f"  - {m.name:<16} {m.normalized:5.1f}/100   ({m.raw_value:.3f} {m.unit})"
            )
        lines.append(
            f"Robot output: {self.trajectory.hand_model} "
            f"({len(self.trajectory.joint_names)} joints, {len(self.trajectory.points)} waypoints)"
        )
        return "\n".join(lines)


class MimicPipeline:
    """Run capture -> score -> retarget against a chosen robot hand."""

    def __init__(self, hand: RobotHandModel = GENERIC_HAND):
        self.hand = hand

    def run(self, capture: HandCapture) -> MimicResult:
        series = capture_to_joint_angles(capture)
        report = score_joint_series(series, task_id=capture.task_id)
        trajectory = retarget_joint_series(series, hand=self.hand)
        return MimicResult(report=report, trajectory=trajectory, capture=capture)

    def mimicry_fidelity(
        self, target: HandCapture, executed: HandCapture
    ) -> float:
        """Score how well an ``executed`` (e.g. robot-replayed) capture mimics a target."""
        t_traj = retarget_joint_series(capture_to_joint_angles(target), hand=self.hand)
        e_traj = retarget_joint_series(capture_to_joint_angles(executed), hand=self.hand)
        return fidelity(t_traj, e_traj)
