import numpy as np

from mimic.capture import synthesize_capture
from mimic.scoring import score_capture
from mimic.scoring import metrics


def test_score_report_well_formed():
    cap = synthesize_capture(task="grasp", duration=4.0)
    report = score_capture(cap)
    assert 0.0 <= report.overall_score <= 100.0
    assert report.grade in {"A", "B", "C", "D", "F"}
    assert len(report.metrics) == 5
    for m in report.metrics:
        assert 0.0 <= m.normalized <= 100.0


def test_tremor_lowers_tremor_metric():
    clean = score_capture(synthesize_capture(task="tapping", duration=4.0, tremor=0.0))
    shaky = score_capture(synthesize_capture(task="tapping", duration=4.0, tremor=0.02))
    clean_t = clean.metric("tremor").normalized
    shaky_t = shaky.metric("tremor").normalized
    # More tremor -> more 4-12Hz power -> lower (worse) tremor score.
    assert shaky_t <= clean_t


def test_sparc_smoother_signal_scores_higher():
    fs = 100.0
    t = np.linspace(0, 2, int(fs * 2))
    smooth = np.sin(2 * np.pi * 1.0 * t)          # single clean oscillation
    jerky = smooth + 0.4 * np.sin(2 * np.pi * 9 * t)
    s_smooth = metrics.movement_smoothness(smooth, fs)
    s_jerky = metrics.movement_smoothness(jerky, fs)
    assert s_smooth > s_jerky  # less negative = smoother


def test_range_of_motion_matches_ptp():
    sig = np.array([0.0, 0.5, 1.2, 0.3])
    assert abs(metrics.range_of_motion(sig) - 1.2) < 1e-9
