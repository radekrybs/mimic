"""Generate a URDF kinematic description of a robot hand model.

The URDF lets the retargeted :class:`JointTrajectory` be visualised/simulated in
standard ROS tooling (RViz, Gazebo, MoveIt). Link geometry is intentionally
simple (thin boxes) — the joint tree, axes, and limits are what matter for
driving and validating the trajectory.
"""

from __future__ import annotations

from xml.sax.saxutils import escape

from .model import RobotHandModel, GENERIC_HAND


def _link(name: str, length: float = 0.03) -> str:
    return f"""  <link name="{escape(name)}">
    <visual>
      <geometry><box size="0.012 0.012 {length:.3f}"/></geometry>
      <origin xyz="0 0 {length/2:.3f}" rpy="0 0 0"/>
    </visual>
  </link>"""


def hand_to_urdf(hand: RobotHandModel = GENERIC_HAND) -> str:
    """Return a URDF (XML) string describing ``hand``."""
    links: dict[str, None] = {"palm": None}
    for j in hand.joints:
        links[j.parent_link] = None
        if j.child_link:
            links[j.child_link] = None

    parts = [f'<?xml version="1.0"?>', f'<robot name="{escape(hand.name)}">']
    # Base link (palm) gets a slightly larger box.
    parts.append("""  <link name="palm">
    <visual>
      <geometry><box size="0.08 0.02 0.08"/></geometry>
    </visual>
  </link>""")
    for name in links:
        if name == "palm":
            continue
        parts.append(_link(name))

    for j in hand.joints:
        ax = " ".join(f"{a:.1f}" for a in j.axis)
        child = j.child_link or f"{j.name}_link"
        if child not in links:
            parts.append(_link(child))
        parts.append(f"""  <joint name="{escape(j.name)}" type="revolute">
    <parent link="{escape(j.parent_link)}"/>
    <child link="{escape(child)}"/>
    <axis xyz="{ax}"/>
    <limit lower="{j.lower:.3f}" upper="{j.upper:.3f}" effort="5.0" velocity="6.0"/>
    <origin xyz="0 0 0.03" rpy="0 0 0"/>
  </joint>""")

    parts.append("</robot>")
    return "\n".join(parts)
