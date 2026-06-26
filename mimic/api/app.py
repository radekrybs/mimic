"""MIMIC HTTP API.

Endpoints
---------
``GET  /``                     service metadata
``GET  /health``               liveness probe
``GET  /tasks``                the standard validation task battery
``GET  /tasks/{id}``           one task's protocol
``POST /score``                capture -> validation report
``POST /mimic``                capture -> report + robot joint trajectory (+ROS)
``POST /capture/video``        upload a video -> capture (requires vision extra)
``POST /fidelity``             how well an executed run mimics a target
``GET  /robot/urdf``           URDF of the target robot hand
``GET  /demo/{task}``          synthetic capture + full pipeline (no camera)
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import Response, JSONResponse

from ..version import __version__
from ..pipeline import MimicPipeline
from ..robotic import GENERIC_HAND, hand_to_urdf
from ..robotic.retarget import fidelity
from ..kinematics import capture_to_joint_angles
from ..robotic import retarget_joint_series
from ..tasks import list_tasks, get_task
from ..capture import synthesize_capture, capture_from_video, mediapipe_available
from ..capture.video import VideoCaptureError
from .models import (
    TaskInfo,
    ScoreRequest,
    MimicRequest,
    MimicResponse,
    FidelityRequest,
    FidelityResponse,
)


def _interpret_fidelity(value: float) -> str:
    if value >= 90:
        return "Excellent mimicry — robot motion is near-indistinguishable from the human target."
    if value >= 75:
        return "Good mimicry — minor joint-level deviations."
    if value >= 50:
        return "Fair mimicry — noticeable deviations; review gains/limits."
    return "Poor mimicry — trajectory diverges substantially from the target."


def create_app() -> FastAPI:
    app = FastAPI(
        title="MIMIC API",
        version=__version__,
        description=(
            "A hand-function validation standard for robotic hands, derived "
            "from human hand agility and performance. Capture a human hand, "
            "score it, and emit a robot-executable trajectory that mimics it."
        ),
    )
    pipeline = MimicPipeline(hand=GENERIC_HAND)

    @app.get("/", tags=["meta"])
    def root():
        return {
            "name": "MIMIC API",
            "version": __version__,
            "vision_backend": mediapipe_available(),
            "robot_hand": GENERIC_HAND.name,
            "n_robot_joints": len(GENERIC_HAND.joints),
            "docs": "/docs",
        }

    @app.get("/health", tags=["meta"])
    def health():
        return {"status": "ok"}

    @app.get("/tasks", response_model=list[TaskInfo], tags=["tasks"])
    def tasks():
        return [
            TaskInfo(
                id=t.id, name=t.name, description=t.description,
                duration_s=t.duration_s, primary_metrics=t.primary_metrics,
                instructions=t.instructions,
            )
            for t in list_tasks()
        ]

    @app.get("/tasks/{task_id}", response_model=TaskInfo, tags=["tasks"])
    def task(task_id: str):
        try:
            t = get_task(task_id)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return TaskInfo(
            id=t.id, name=t.name, description=t.description,
            duration_s=t.duration_s, primary_metrics=t.primary_metrics,
            instructions=t.instructions,
        )

    @app.post("/score", tags=["scoring"])
    def score(req: ScoreRequest):
        result = pipeline.run(req.capture)
        return result.report

    @app.post("/mimic", response_model=MimicResponse, tags=["robotic"])
    def mimic(req: MimicRequest):
        result = pipeline.run(req.capture)
        ros = result.trajectory.to_ros_msg() if req.ros else None
        return MimicResponse(
            report=result.report,
            trajectory=result.trajectory,
            ros_trajectory=ros,
        )

    @app.post("/fidelity", response_model=FidelityResponse, tags=["robotic"])
    def fidelity_endpoint(req: FidelityRequest):
        t_traj = retarget_joint_series(capture_to_joint_angles(req.target))
        e_traj = retarget_joint_series(capture_to_joint_angles(req.executed))
        val = fidelity(t_traj, e_traj)
        return FidelityResponse(fidelity=val, interpretation=_interpret_fidelity(val))

    @app.post("/capture/video", tags=["capture"])
    async def capture_video(
        file: UploadFile = File(...),
        task_id: str | None = Query(None),
    ):
        if not mediapipe_available():
            raise HTTPException(
                status_code=503,
                detail="Vision backend not installed. Install 'mimic-api[vision]'.",
            )
        import tempfile, os

        suffix = os.path.splitext(file.filename or "upload.mp4")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        try:
            capture = capture_from_video(tmp_path, task_id=task_id)
        except VideoCaptureError as e:
            raise HTTPException(status_code=422, detail=str(e))
        finally:
            os.unlink(tmp_path)
        return capture

    @app.get("/robot/urdf", tags=["robotic"])
    def robot_urdf():
        return Response(content=hand_to_urdf(GENERIC_HAND), media_type="application/xml")

    @app.get("/demo/{task}", tags=["demo"])
    def demo(task: str, tremor: float = Query(0.0, ge=0.0, le=0.05)):
        archetype = {
            "finger_tapping": "tapping",
            "finger_individuation": "tapping",
            "pinch": "pinch",
            "grasp_release": "grasp",
            "sequential_opposition": "grasp",
        }.get(task, "grasp")
        capture = synthesize_capture(task=archetype, tremor=tremor, task_id=task)
        result = pipeline.run(capture)
        return JSONResponse(
            {
                "summary": result.summary(),
                "report": result.report.model_dump(),
                "trajectory_preview": {
                    "hand_model": result.trajectory.hand_model,
                    "joint_names": result.trajectory.joint_names,
                    "n_points": len(result.trajectory.points),
                    "first_point": result.trajectory.points[0].model_dump(),
                },
            }
        )

    return app


app = create_app()
