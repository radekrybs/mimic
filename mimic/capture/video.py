"""Webcam / video -> :class:`HandCapture` via MediaPipe Hands.

This is the only stage that needs heavyweight native deps (``mediapipe`` +
``opencv``), so they are imported lazily and the rest of MIMIC runs without
them. Install with ``pip install 'mimic-api[vision]'`` to enable it.

MediaPipe already emits the exact 21-landmark topology MIMIC uses, so the
mapping is 1:1.
"""

from __future__ import annotations

from typing import Optional

from ..schemas import HandCapture, HandFrame, Landmark, Handedness


class VideoCaptureError(RuntimeError):
    """Raised when the vision backend is unavailable or a video can't be read."""


def mediapipe_available() -> bool:
    try:
        import mediapipe  # noqa: F401
        import cv2  # noqa: F401
        return True
    except Exception:
        return False


def capture_from_video(
    source: str | int = 0,
    fps: float = 30.0,
    max_frames: Optional[int] = None,
    task_id: Optional[str] = None,
    min_detection_confidence: float = 0.5,
) -> HandCapture:
    """Extract a :class:`HandCapture` from a video file or camera index.

    Parameters
    ----------
    source: path to a video file, or an integer webcam index (default 0).
    max_frames: stop after this many frames (``None`` = until stream ends).
    """
    if not mediapipe_available():
        raise VideoCaptureError(
            "Vision backend not installed. Run: pip install 'mimic-api[vision]'"
        )

    import cv2
    import mediapipe as mp

    mp_hands = mp.solutions.hands
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise VideoCaptureError(f"Could not open video source: {source!r}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    frames = []
    detected_handedness = Handedness.RIGHT

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        ) as hands:
            idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)
                t = idx / native_fps
                if result.multi_hand_landmarks:
                    hand_lms = result.multi_hand_landmarks[0]
                    landmarks = [
                        Landmark(x=lm.x, y=lm.y, z=lm.z)
                        for lm in hand_lms.landmark
                    ]
                    frames.append(HandFrame(timestamp=t, landmarks=landmarks))
                    if result.multi_handedness:
                        label = result.multi_handedness[0].classification[0].label
                        detected_handedness = (
                            Handedness.LEFT if label.lower().startswith("l")
                            else Handedness.RIGHT
                        )
                idx += 1
                if max_frames is not None and idx >= max_frames:
                    break
    finally:
        cap.release()

    if not frames:
        raise VideoCaptureError("No hand detected in the provided video source.")

    return HandCapture(
        subject_id=None,
        handedness=detected_handedness,
        task_id=task_id,
        fps=native_fps,
        frames=frames,
        source="video" if isinstance(source, str) else "webcam",
    )
