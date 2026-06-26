# MIMIC

**A hand-function validation standard for robotic hands, derived from human hand agility and performance.**

MIMIC captures a *human* hand performing a task, scores it against a battery of
agility/performance metrics, and retargets the motion into a *robot-executable*
joint trajectory — so a robotic hand can be driven to **mimic** the human, and
then be re-captured and re-scored against the same standard to prove it.

It is the robotics counterpart to a clinical hand-function API: instead of
validating a recovering human hand, MIMIC validates a robotic hand against the
human gold standard.

```
   capture            kinematics          scoring             robotic
 ┌──────────┐       ┌────────────┐      ┌───────────┐      ┌──────────────┐
 │ webcam / │  ──▶  │ 21 land-   │ ──▶  │ MIMIC     │  ──▶ │ joint        │
 │ video    │       │ marks →    │      │ score     │      │ trajectory   │
 │ (or JSON)│       │ joint      │      │ 0–100 +   │      │ + ROS + URDF │
 └──────────┘       │ angles     │      │ grade     │      └──────────────┘
                    └────────────┘      └───────────┘
```

The canonical exchange format is a **`HandCapture`** — a time series of 21-point
hand landmarks (the MediaPipe Hands topology). Every stage consumes or produces
it, so the vision front-end is fully swappable: webcam, data glove, or mocap.

---

## Install

```bash
pip install -e .            # core library + HTTP API + CLI
pip install -e ".[vision]"  # adds webcam/video capture (mediapipe + opencv)
pip install -e ".[dev]"     # adds pytest + httpx for the test suite
```

Python ≥ 3.10. The core has no native dependencies, so scoring and retargeting
run in headless/CI environments without a camera.

## Quick start (no camera needed)

```bash
mimic tasks                          # list the standard task battery
mimic demo grasp_release             # synthesise → score → retarget, full report
mimic demo finger_tapping --tremor 0.02   # inject tremor and watch the score drop
mimic urdf --out hand.urdf           # URDF of the target robot hand
mimic serve --port 8000              # run the HTTP API (docs at /docs)
python examples/run_pipeline.py      # end-to-end incl. mimicry-fidelity check
```

In Python:

```python
from mimic import MimicPipeline
from mimic.capture import synthesize_capture   # or capture_from_video(...)

capture = synthesize_capture(task="grasp", task_id="grasp_release")
result  = MimicPipeline().run(capture)

print(result.summary())
robot_trajectory = result.trajectory           # ROS-ready JointTrajectory
ros_msg          = robot_trajectory.to_ros_msg()
```

From a real webcam/video (requires the `vision` extra):

```python
from mimic.capture import capture_from_video
capture = capture_from_video("clip.mp4", task_id="finger_tapping")
```

## The validation standard

### Task battery (`mimic.tasks`)

| Task | Probes | Description |
|------|--------|-------------|
| `finger_tapping` | speed, smoothness, tremor | Rapid repetitive index flexion |
| `pinch` | range of motion, smoothness | Thumb–index precision opposition |
| `grasp_release` | ROM, speed, smoothness | Whole-hand power grip open/close |
| `sequential_opposition` | independence, smoothness, ROM | Thumb touches each fingertip in turn |
| `finger_individuation` | independence, tremor | Flex one finger, hold the rest still |

### Metrics (`mimic.scoring`)

Each raw metric is normalised to **0–100 where 100 = healthy adult human
reference**, then combined into an overall score (A–F grade). The overall is
**task-weighted**: the metrics a task is designed to probe count double, so a
power grasp is not penalised for low finger-independence.

| Metric | What it measures | Method |
|--------|------------------|--------|
| `range_of_motion` | Joint excursion | Peak-to-peak flexion over active joints |
| `peak_velocity` | Speed | Max angular velocity |
| `smoothness` | Movement quality | Spectral arc length (SPARC) |
| `independence` | Dexterity / individuation | Non-enslavement of non-mover fingers |
| `tremor` | Stability | Spectral power in the 4–12 Hz band |

Reference bands live in one place (`mimic/scoring/engine.py::_REFERENCE`) so the
standard can be **versioned and re-calibrated** against a real normative cohort.
The shipped bands are a v0 calibration against a healthy-reference profile.

## Robot retargeting (`mimic.robotic`)

Human joint angles are mapped onto a target robot hand model — by default
`mimic_generic_hand`, a 19-DOF anthropomorphic hand (per-finger MCP flexion +
abduction, PIP, coupled DIP; thumb with opposition). Each robot joint declares
its source human DOF, a gain, and mechanical limits; positions are clamped to
those limits and velocities estimated by finite difference. Swap
`mimic.robotic.model.GENERIC_HAND` to target specific hardware (Shadow, Allegro,
…).

Outputs:

* **Generic `JointTrajectory`** — `mimic.schemas.JointTrajectory`.
* **ROS** — `trajectory.to_ros_msg()` yields a `trajectory_msgs/JointTrajectory`
  JSON dict, publishable via rosbridge / `ros2 topic pub`.
* **URDF** — `mimic.robotic.hand_to_urdf()` for RViz / Gazebo / MoveIt.

### Closing the loop: mimicry fidelity

Because the scorer and the retargeter consume the *same* joint-angle series, a
robot that replays the trajectory can be re-captured and compared to the human
target:

```python
fidelity = MimicPipeline().mimicry_fidelity(target=human_capture, executed=robot_capture)
# 100 = near-indistinguishable from the human; lower = more joint-level drift
```

That fidelity number is the headline MIMIC result for a robotic hand: *how well
does it mimic a human?*

## HTTP API (`mimic.api`)

```bash
mimic serve            # → http://127.0.0.1:8000  (interactive docs at /docs)
```

| Method & path | Purpose |
|---------------|---------|
| `GET  /tasks`, `/tasks/{id}` | The standard task battery + protocols |
| `POST /score` | `HandCapture` → validation report |
| `POST /mimic` | `HandCapture` → report + robot trajectory (`?ros=true`) |
| `POST /capture/video` | Upload a video → `HandCapture` (needs `vision` extra) |
| `POST /fidelity` | target vs executed capture → mimicry fidelity |
| `GET  /robot/urdf` | URDF of the target robot hand |
| `GET  /demo/{task}` | Synthetic capture + full pipeline, no camera |

## Project layout

```
mimic/
  schemas.py        canonical data contracts (HandCapture, JointTrajectory, …)
  geometry.py       vector math for angle computation
  capture/          video → landmarks, synthetic generator, JSON I/O
  kinematics/       landmarks → joint angles
  scoring/          metrics + normalising engine (the "standard")
  robotic/          robot hand model, retargeting, ROS + URDF emitters
  tasks/            the standard task battery
  api/              FastAPI app
  pipeline.py       capture → score → retarget orchestrator
  cli.py            `mimic` command-line entry point
tests/              pytest suite (run: pytest)
examples/           runnable end-to-end example + sample artefacts
models/             generated URDF
```

## Testing

```bash
pytest -q
```

## Status & roadmap

This is a working v0 scaffold. Natural next steps:

* Replace the v0 reference bands with **real human normative data** per task.
* **Per-task** robot hand profiles and inverse-kinematics-based retargeting.
* Contact / force metrics (grip stability) beyond kinematics.
* Live streaming endpoint for real-time mimicry.

## License

Apache-2.0.
