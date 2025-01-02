from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2


@dataclass(slots=True)
class DetectionConfig:
    model_path: str = "yolov8n.pt"
    confidence: float = 0.25
    classes: list[int] | None = None


class Detector:
    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        self._model: Any | None = None

    def load(self) -> Any:
        from ultralytics import YOLO

        self._model = YOLO(self.config.model_path)
        return self._model

    def _predict_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"conf": self.config.confidence}
        if self.config.classes:
            kwargs["classes"] = self.config.classes
        return kwargs

    def detect_image(self, image_path: str | Path) -> Any:
        if self._model is None:
            self.load()
        return self._model.predict(source=str(image_path), **self._predict_kwargs())

    def detect_frame(self, frame: Any) -> Any:
        if self._model is None:
            self.load()
        return self._model.predict(source=frame, verbose=False, **self._predict_kwargs())

    @staticmethod
    def read_image(image_path: str | Path) -> Any:
        return cv2.imread(str(image_path))
