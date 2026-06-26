from mimic.capture import synthesize_capture
from mimic.robotic import retarget_capture, GENERIC_HAND, hand_to_urdf
from mimic.robotic.retarget import fidelity


def test_retarget_shape_and_limits():
    cap = synthesize_capture(task="grasp", duration=3.0, fps=30)
    traj = retarget_capture(cap)
    assert traj.joint_names == GENERIC_HAND.joint_names
    assert len(traj.points) == len(cap.frames)
    # Every position must respect the robot joint limits.
    for pt in traj.points:
        for joint, value in zip(GENERIC_HAND.joints, pt.positions):
            assert joint.lower - 1e-6 <= value <= joint.upper + 1e-6


def test_ros_serialization():
    cap = synthesize_capture(task="pinch", duration=2.0)
    traj = retarget_capture(cap)
    msg = traj.to_ros_msg()
    assert "joint_names" in msg and "points" in msg
    assert msg["points"][0]["time_from_start"].keys() >= {"sec", "nanosec"}
    assert len(msg["joint_names"]) == len(GENERIC_HAND.joints)


def test_identical_capture_has_perfect_fidelity():
    cap = synthesize_capture(task="grasp", duration=2.0, seed=1)
    traj = retarget_capture(cap)
    assert fidelity(traj, traj) > 99.0


def test_different_motion_lowers_fidelity():
    a = retarget_capture(synthesize_capture(task="grasp", duration=2.0))
    b = retarget_capture(synthesize_capture(task="tapping", duration=2.0))
    assert fidelity(a, b) < fidelity(a, a)


def test_urdf_is_valid_xml():
    import xml.etree.ElementTree as ET

    urdf = hand_to_urdf(GENERIC_HAND)
    root = ET.fromstring(urdf)
    assert root.tag == "robot"
    joints = root.findall("joint")
    assert len(joints) == len(GENERIC_HAND.joints)
