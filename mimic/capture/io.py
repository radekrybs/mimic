"""Load / save captures as JSON (the canonical interchange format)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from ..schemas import HandCapture


def save_capture(capture: HandCapture, path: Union[str, Path]) -> None:
    Path(path).write_text(capture.model_dump_json(indent=2))


def load_capture(path: Union[str, Path]) -> HandCapture:
    data = json.loads(Path(path).read_text())
    return HandCapture.model_validate(data)
