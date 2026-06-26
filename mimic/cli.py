"""Command-line interface for MIMIC.

Examples
--------
    mimic tasks
    mimic demo grasp_release --tremor 0.01
    mimic score capture.json
    mimic mimic capture.json --out trajectory.json --ros
    mimic capture-video clip.mp4 --task finger_tapping --out capture.json
    mimic urdf --out hand.urdf
    mimic serve --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys

from .version import __version__
from .pipeline import MimicPipeline
from .capture import synthesize_capture, load_capture, save_capture
from .tasks import list_tasks, get_task
from .robotic import hand_to_urdf, GENERIC_HAND


def _cmd_tasks(args) -> int:
    for t in list_tasks():
        print(f"{t.id:<24} {t.name:<28} ~{t.duration_s:.0f}s  [{', '.join(t.primary_metrics)}]")
    return 0


def _cmd_demo(args) -> int:
    archetype = {
        "finger_tapping": "tapping",
        "finger_individuation": "tapping",
        "pinch": "pinch",
        "grasp_release": "grasp",
        "sequential_opposition": "grasp",
    }.get(args.task, "grasp")
    capture = synthesize_capture(task=archetype, tremor=args.tremor, task_id=args.task)
    result = MimicPipeline().run(capture)
    print(result.summary())
    if args.out:
        save_capture(capture, args.out)
        print(f"\nSynthetic capture written to {args.out}")
    return 0


def _cmd_score(args) -> int:
    capture = load_capture(args.capture)
    result = MimicPipeline().run(capture)
    print(result.summary())
    return 0


def _cmd_mimic(args) -> int:
    capture = load_capture(args.capture)
    result = MimicPipeline().run(capture)
    print(result.summary(), file=sys.stderr)
    payload = result.trajectory.model_dump()
    if args.ros:
        payload = result.trajectory.to_ros_msg()
    text = json.dumps(payload, indent=2)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"Trajectory written to {args.out}", file=sys.stderr)
    else:
        print(text)
    return 0


def _cmd_capture_video(args) -> int:
    from .capture import capture_from_video
    from .capture.video import VideoCaptureError

    source = int(args.source) if args.source.isdigit() else args.source
    try:
        capture = capture_from_video(source, task_id=args.task)
    except VideoCaptureError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    save_capture(capture, args.out)
    print(f"Captured {len(capture.frames)} frames -> {args.out}")
    return 0


def _cmd_urdf(args) -> int:
    urdf = hand_to_urdf(GENERIC_HAND)
    if args.out:
        with open(args.out, "w") as f:
            f.write(urdf)
        print(f"URDF written to {args.out}")
    else:
        print(urdf)
    return 0


def _cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("mimic.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mimic", description="MIMIC hand-function validation CLI.")
    p.add_argument("--version", action="version", version=f"mimic {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("tasks", help="List the standard task battery.").set_defaults(func=_cmd_tasks)

    d = sub.add_parser("demo", help="Run the full pipeline on a synthetic capture.")
    d.add_argument("task", choices=[t.id for t in list_tasks()])
    d.add_argument("--tremor", type=float, default=0.0)
    d.add_argument("--out", help="Optionally save the synthetic capture JSON.")
    d.set_defaults(func=_cmd_demo)

    s = sub.add_parser("score", help="Score a capture JSON file.")
    s.add_argument("capture")
    s.set_defaults(func=_cmd_score)

    m = sub.add_parser("mimic", help="Retarget a capture into a robot trajectory.")
    m.add_argument("capture")
    m.add_argument("--out", help="Output trajectory JSON path.")
    m.add_argument("--ros", action="store_true", help="Emit ROS JointTrajectory format.")
    m.set_defaults(func=_cmd_mimic)

    cv = sub.add_parser("capture-video", help="Extract a capture from video (needs vision extra).")
    cv.add_argument("source", help="Video file path or webcam index.")
    cv.add_argument("--task", default=None)
    cv.add_argument("--out", required=True)
    cv.set_defaults(func=_cmd_capture_video)

    u = sub.add_parser("urdf", help="Print/save the robot hand URDF.")
    u.add_argument("--out")
    u.set_defaults(func=_cmd_urdf)

    sv = sub.add_parser("serve", help="Run the HTTP API.")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(func=_cmd_serve)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
