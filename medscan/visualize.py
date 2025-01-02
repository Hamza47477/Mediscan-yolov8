from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2


def render_results(results: Any) -> Any:
    if not results:
        return None
    first = results[0]
    if hasattr(first, "plot"):
        return first.plot()
    return None


def save_render(output_path: str | Path, frame: Any) -> None:
    cv2.imwrite(str(output_path), frame)

