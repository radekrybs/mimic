"""Definition of the target robot hand model.

The default is a generic anthropomorphic hand: five fingers, each with an MCP
flexion + abduction and PIP/DIP flexion (DIP coupled to PIP, as on most tendon
-driven robotic hands), and a thumb with an extra opposition DOF. Joint limits
are taken to be representative of dexterous research hands (e.g. Shadow/Allegro
class). Swap this object out to target a specific hardware platform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class RobotJoint:
    name: str
    lower: float          # rad
    upper: float          # rad
    # Which human joint angle drives this robot joint, and a linear gain.
    source: str = ""
    gain: float = 1.0
    parent_link: str = "palm"
    child_link: str = ""
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0)

    def clamp(self, value: float) -> float:
        return max(self.lower, min(self.upper, value))


@dataclass
class RobotHandModel:
    name: str
    joints: List[RobotJoint] = field(default_factory=list)

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.joints]

    def joint(self, name: str) -> RobotJoint:
        return next(j for j in self.joints if j.name == name)


def _finger_joints(finger: str, abduct: bool = True) -> List[RobotJoint]:
    js = [
        RobotJoint(
            name=f"{finger}_mcp",
            lower=-0.2, upper=1.6,
            source=f"{finger}_mcp_flex", gain=1.0,
            parent_link="palm", child_link=f"{finger}_proximal",
            axis=(0.0, 0.0, 1.0),
        ),
        RobotJoint(
            name=f"{finger}_pip",
            lower=0.0, upper=1.8,
            source=f"{finger}_pip_flex", gain=1.0,
            parent_link=f"{finger}_proximal", child_link=f"{finger}_middle",
            axis=(0.0, 0.0, 1.0),
        ),
        # DIP coupled to PIP on most robot hands (≈ 2/3 of PIP travel).
        RobotJoint(
            name=f"{finger}_dip",
            lower=0.0, upper=1.5,
            source=f"{finger}_dip_flex", gain=1.0,
            parent_link=f"{finger}_middle", child_link=f"{finger}_distal",
            axis=(0.0, 0.0, 1.0),
        ),
    ]
    if abduct:
        js.insert(
            1,
            RobotJoint(
                name=f"{finger}_abd",
                lower=-0.35, upper=0.35,
                source=f"{finger}_abd", gain=1.0,
                parent_link="palm", child_link=f"{finger}_proximal",
                axis=(1.0, 0.0, 0.0),
            ),
        )
    return js


def _build_generic_hand() -> RobotHandModel:
    joints: List[RobotJoint] = []
    # Thumb: opposition + MCP/IP flexion. Opposition maps the 0..1 scalar onto
    # the thumb's rotation toward the palm.
    joints.append(
        RobotJoint(
            name="thumb_opp", lower=0.0, upper=1.4,
            source="thumb_opposition", gain=1.4,
            parent_link="palm", child_link="thumb_metacarpal", axis=(0.0, 1.0, 0.0),
        )
    )
    joints.append(
        RobotJoint(
            name="thumb_mcp", lower=-0.2, upper=1.2,
            source="thumb_mcp_flex", gain=1.0,
            parent_link="thumb_metacarpal", child_link="thumb_proximal", axis=(0.0, 0.0, 1.0),
        )
    )
    joints.append(
        RobotJoint(
            name="thumb_ip", lower=0.0, upper=1.5,
            source="thumb_ip_flex", gain=1.0,
            parent_link="thumb_proximal", child_link="thumb_distal", axis=(0.0, 0.0, 1.0),
        )
    )
    for finger in ("index", "middle", "ring", "pinky"):
        joints.extend(_finger_joints(finger, abduct=True))
    return RobotHandModel(name="mimic_generic_hand", joints=joints)


#: The default retargeting target.
GENERIC_HAND = _build_generic_hand()
