"""Small vector-geometry helpers used by the kinematics stage."""

from __future__ import annotations

import numpy as np


def to_vec(landmark) -> np.ndarray:
    """Convert a :class:`mimic.schemas.Landmark` to a numpy 3-vector."""
    return np.array([landmark.x, landmark.y, landmark.z], dtype=float)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Unsigned angle (radians) between two vectors, robust to zero length."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cosang = np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0)
    return float(np.arccos(cosang))


def joint_flexion(parent: np.ndarray, joint: np.ndarray, child: np.ndarray) -> float:
    """Flexion angle (radians) at ``joint``.

    Defined as the supplement of the interior bone angle, so a fully extended
    (straight) finger gives 0 and increasing flexion gives a larger value. This
    matches the clinical convention where neutral = 0 degrees of flexion.
    """
    incoming = parent - joint
    outgoing = child - joint
    interior = angle_between(incoming, outgoing)
    return float(np.pi - interior)


def signed_angle_in_plane(
    a: np.ndarray, b: np.ndarray, normal: np.ndarray
) -> float:
    """Signed angle (radians) from ``a`` to ``b`` measured about ``normal``."""
    a2 = a - normal * np.dot(a, normal) / (np.dot(normal, normal) + 1e-12)
    b2 = b - normal * np.dot(b, normal) / (np.dot(normal, normal) + 1e-12)
    unsigned = angle_between(a2, b2)
    cross = np.cross(a2, b2)
    sign = np.sign(np.dot(cross, normal))
    return float(unsigned * (sign if sign != 0 else 1.0))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))
