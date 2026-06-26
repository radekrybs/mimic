"""End-to-end MIMIC example — no camera required.

Synthesises a human 'grasp & release', scores it, retargets it to the generic
robot hand, then demonstrates the mimicry-fidelity check by comparing the human
target against a slightly degraded 'robot replay'.

Run:  python examples/run_pipeline.py
"""

from mimic import MimicPipeline
from mimic.capture import synthesize_capture, save_capture
from mimic.robotic import hand_to_urdf, GENERIC_HAND


def main() -> None:
    # 1. Capture a human hand (synthetic stand-in for a webcam capture).
    human = synthesize_capture(task="grasp", duration=4.0, task_id="grasp_release")

    # 2. + 3. Score it and retarget to the robot in one pass.
    pipeline = MimicPipeline()
    result = pipeline.run(human)
    print(result.summary())

    # 4. Mimicry fidelity: pretend the robot replayed the motion with a little
    #    tracking error (extra tremor) and measure how faithful it is.
    robot_replay = synthesize_capture(
        task="grasp", duration=4.0, tremor=0.004, seed=7, task_id="grasp_release"
    )
    fidelity = pipeline.mimicry_fidelity(target=human, executed=robot_replay)
    print(f"\nRobot mimicry fidelity vs human target: {fidelity:.1f}/100")

    # Persist artefacts.
    save_capture(human, "examples/sample_capture.json")
    with open("examples/sample_trajectory.json", "w") as f:
        f.write(result.trajectory.model_dump_json(indent=2))
    with open("models/mimic_generic_hand.urdf", "w") as f:
        f.write(hand_to_urdf(GENERIC_HAND))
    print("\nWrote examples/sample_capture.json, examples/sample_trajectory.json,")
    print("and models/mimic_generic_hand.urdf")


if __name__ == "__main__":
    main()
