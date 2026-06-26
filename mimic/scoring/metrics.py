"""Low-level agility / performance metrics.

Each function operates on numpy arrays so they are independent of the pydantic
schemas and trivially unit-testable. They implement established movement-science
measures rather than ad-hoc heuristics:

* **Range of motion** — peak-to-peak joint excursion.
* **Peak angular velocity** — fastest joint rotation achieved.
* **SPARC smoothness** — spectral arc length of the speed profile, a
  validated, amplitude- and duration-robust smoothness measure
  (Balasubramanian et al., 2015).
* **Finger independence** — how little non-target fingers move when one finger
  is the mover (1 = perfectly individuated).
* **Tremor power ratio** — fraction of signal power in the 4–12 Hz band.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _diff(signal: np.ndarray, dt: float) -> np.ndarray:
    if len(signal) < 2:
        return np.zeros_like(signal)
    return np.gradient(signal, dt)


def range_of_motion(series: np.ndarray) -> float:
    """Peak-to-peak excursion of a joint angle (radians)."""
    if series.size == 0:
        return 0.0
    return float(np.ptp(series))


def peak_angular_velocity(series: np.ndarray, dt: float) -> float:
    """Maximum absolute angular velocity (rad/s)."""
    if series.size < 2:
        return 0.0
    return float(np.max(np.abs(_diff(series, dt))))


def sparc(speed: np.ndarray, fs: float, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Spectral arc length smoothness of a speed profile.

    More negative = less smooth; a single smooth reaching movement is around
    ``-1.4`` to ``-1.6``. Returns 0 for degenerate input.
    """
    if speed.size < 4 or np.allclose(speed, 0):
        return 0.0
    # Zero-pad to improve frequency resolution.
    n = int(2 ** np.ceil(np.log2(len(speed) * 4)))
    spec = np.abs(np.fft.rfft(speed, n=n))
    freq = np.fft.rfftfreq(n, d=1.0 / fs)
    if spec.max() <= 0:
        return 0.0
    spec = spec / spec.max()

    # Keep up to fc OR until amplitude drops below threshold.
    inrange = freq <= fc
    spec_c = spec[inrange]
    freq_c = freq[inrange]
    above = np.where(spec_c >= amp_th)[0]
    if above.size < 2:
        return 0.0
    spec_c = spec_c[: above[-1] + 1]
    freq_c = freq_c[: above[-1] + 1]

    df = (freq_c[-1] - freq_c[0]) if freq_c[-1] != freq_c[0] else 1.0
    dspec = np.diff(spec_c)
    dfreq = np.diff(freq_c) / df
    arc = -np.sum(np.sqrt(dfreq**2 + (dspec) ** 2))
    return float(arc)


def movement_smoothness(series: np.ndarray, fs: float) -> float:
    """Spectral-arc-length smoothness of a joint-angle signal.

    SPARC is evaluated on the mean-removed angle trajectory: a movement made of
    few low-frequency components traces a short spectral arc (smooth, value near
    0), while added high-frequency content lengthens the arc (jerky, more
    negative). Operating on the signal rather than its derivative avoids the
    derivative's spurious amplification of high frequencies.
    """
    if series.size < 4:
        return 0.0
    return sparc(series - np.mean(series), fs, fc=12.0)


def finger_independence(columns: Dict[str, np.ndarray], dt: float) -> float:
    """How individuated finger motion is, in ``[0, 1]``.

    For each finger we take its flexion speed; at every instant the "mover" is
    the fastest finger. Independence is 1 minus the mean ratio of non-mover
    speed to mover speed, so synchronised (enslaved) fingers score low.
    """
    fingers = ["thumb", "index", "middle", "ring", "pinky"]
    speeds = []
    for f in fingers:
        key = f"{f}_pip_flex" if f != "thumb" else "thumb_ip_flex"
        col = columns.get(key)
        if col is None or col.size < 2:
            speeds.append(np.zeros(2))
        else:
            speeds.append(np.abs(_diff(col, dt)))
    n = min(s.size for s in speeds)
    if n < 2:
        return 1.0
    mat = np.stack([s[:n] for s in speeds])  # (5, n)
    total = mat.sum(axis=0)
    mover = mat.max(axis=0)
    active = total > (np.median(total) * 0.25 + 1e-9)
    if active.sum() == 0:
        return 1.0
    others = total[active] - mover[active]
    ratio = others / (total[active] + 1e-9)
    return float(np.clip(1.0 - np.mean(ratio), 0.0, 1.0))


def tremor_power_ratio(series: np.ndarray, fs: float,
                       lo: float = 4.0, hi: float = 12.0) -> float:
    """Fraction of spectral power in the physiological-tremor band (4–12 Hz)."""
    if series.size < 8 or fs <= 2 * hi:
        return 0.0
    detr = series - np.mean(series)
    spec = np.abs(np.fft.rfft(detr)) ** 2
    freq = np.fft.rfftfreq(len(detr), d=1.0 / fs)
    total = spec.sum()
    if total <= 0:
        return 0.0
    band = spec[(freq >= lo) & (freq <= hi)].sum()
    return float(band / total)


def trajectory_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square error between two equal-length joint trajectories."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    return float(np.sqrt(np.mean((a - b) ** 2)))
