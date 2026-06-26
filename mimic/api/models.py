"""Request/response models specific to the HTTP API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel

from ..schemas import HandCapture, ScoreReport, JointTrajectory


class TaskInfo(BaseModel):
    id: str
    name: str
    description: str
    duration_s: float
    primary_metrics: List[str]
    instructions: str


class ScoreRequest(BaseModel):
    capture: HandCapture


class MimicRequest(BaseModel):
    capture: HandCapture
    hand_model: str = "mimic_generic_hand"
    ros: bool = False


class MimicResponse(BaseModel):
    report: ScoreReport
    trajectory: Optional[JointTrajectory] = None
    ros_trajectory: Optional[dict] = None


class FidelityRequest(BaseModel):
    target: HandCapture
    executed: HandCapture
    hand_model: str = "mimic_generic_hand"


class FidelityResponse(BaseModel):
    fidelity: float
    interpretation: str
