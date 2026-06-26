"""The MIMIC standard task battery.

These are the canonical movements a hand — human or robot — is asked to
perform for validation. They mirror established clinical hand-function probes so
that a robot's score is directly comparable to human normative data:

* **finger_tapping** — index MCP/PIP flexion oscillation (speed + rhythm).
* **pinch** — thumb-index opposition (precision grip).
* **grasp_release** — whole-hand open/close (power grip ROM).
* **sequential_opposition** — thumb touches each fingertip in turn (dexterity).
* **finger_individuation** — flex one finger while holding the others still.

Each task carries the metrics it primarily exercises and an optional reference
``synthesize`` generator used for demos, tests, and as a robot target.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class StandardTask:
    id: str
    name: str
    description: str
    duration_s: float
    primary_metrics: List[str]
    instructions: str
    # Optional synthetic generator: (fps) -> HandCapture. Imported lazily to
    # avoid a cycle with the synthesis module.
    synth_kind: Optional[str] = None


TASKS: Dict[str, StandardTask] = {
    "finger_tapping": StandardTask(
        id="finger_tapping",
        name="Finger Tapping",
        description="Rapid repetitive index-finger flexion/extension.",
        duration_s=5.0,
        primary_metrics=["peak_velocity", "smoothness", "tremor"],
        instructions="Tap the index finger against the thumb as fast and "
        "regularly as possible for 5 seconds.",
        synth_kind="tapping",
    ),
    "pinch": StandardTask(
        id="pinch",
        name="Precision Pinch",
        description="Thumb-to-index opposition and release.",
        duration_s=4.0,
        primary_metrics=["range_of_motion", "smoothness"],
        instructions="Touch the thumb tip to the index tip and release, "
        "repeatedly, with controlled force.",
        synth_kind="pinch",
    ),
    "grasp_release": StandardTask(
        id="grasp_release",
        name="Grasp & Release",
        description="Full-hand power grip open and close.",
        duration_s=6.0,
        primary_metrics=["range_of_motion", "peak_velocity", "smoothness"],
        instructions="Fully open the hand, then close into a fist; repeat.",
        synth_kind="grasp",
    ),
    "sequential_opposition": StandardTask(
        id="sequential_opposition",
        name="Sequential Finger Opposition",
        description="Thumb touches index, middle, ring, pinky in sequence.",
        duration_s=6.0,
        primary_metrics=["independence", "smoothness", "range_of_motion"],
        instructions="Touch the thumb tip to each fingertip in order, then "
        "reverse; keep a steady rhythm.",
        synth_kind="grasp",
    ),
    "finger_individuation": StandardTask(
        id="finger_individuation",
        name="Finger Individuation",
        description="Flex one finger while the others stay extended.",
        duration_s=5.0,
        primary_metrics=["independence", "tremor"],
        instructions="Flex only the index finger up and down while keeping the "
        "other fingers as still as possible.",
        synth_kind="tapping",
    ),
}


def get_task(task_id: str) -> StandardTask:
    if task_id not in TASKS:
        raise KeyError(f"Unknown task '{task_id}'. Known: {sorted(TASKS)}")
    return TASKS[task_id]


def list_tasks() -> List[StandardTask]:
    return list(TASKS.values())
