import numpy as np

from mimic.capture import synthesize_capture
from mimic.kinematics import capture_to_joint_angles, JOINT_NAMES, frame_to_joint_angles


def test_joint_names_complete():
    # 5 fingers x 3 flex joints + 4 abduction + 1 opposition = 20 DOFs.
    assert len(JOINT_NAMES) == 20
    assert "index_pip_flex" in JOINT_NAMES
    assert "thumb_opposition" in JOINT_NAMES


def test_flexion_increases_when_finger_curls():
    cap = synthesize_capture(task="grasp", duration=2.0, fps=30)
    series = capture_to_joint_angles(cap)
    # The index PIP should flex (peak-to-peak excursion) during a grasp.
    pip = np.array(series.column("index_pip_flex"))
    assert np.ptp(pip) > 0.2  # radians


def test_frame_angles_keys_match_joint_names():
    cap = synthesize_capture(task="pinch", duration=1.0)
    angles = frame_to_joint_angles(cap.frames[0])
    assert set(angles.keys()) == set(JOINT_NAMES)


def test_opposition_bounded():
    cap = synthesize_capture(task="pinch", duration=2.0)
    series = capture_to_joint_angles(cap)
    opp = np.array(series.column("thumb_opposition"))
    assert opp.min() >= 0.0 and opp.max() <= 1.0
