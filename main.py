from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from medscan.detector import DetectionConfig, Detector
from medscan.presets import MODEL_PRESETS
from medscan.visualize import render_results, save_render


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MediScan object detection")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Path to an image file")
    source.add_argument("--webcam", nargs="?", const=0, type=int, help="Open a webcam index")
    parser.add_argument("--model", default="nano", choices=sorted(MODEL_PRESETS), help="YOLO preset")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", type=Path, help="Write an annotated image to this path")
    parser.add_argument("--classes", nargs="*", type=int, help="Optional class ids to keep")
    parser.add_argument("--show", action="store_true", help="Display frames in a window")
    return parser.parse_args()


def run_image(detector: Detector, image_path: Path, output_path: Path | None) -> None:
    results = detector.detect_image(image_path)
    annotated = render_results(results)
    print(results)
    if output_path and annotated is not None:
        save_render(output_path, annotated)


def run_webcam(detector: Detector, webcam_index: int, show: bool) -> None:
    capture = cv2.VideoCapture(webcam_index)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open webcam index {webcam_index}")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            results = detector.detect_frame(frame)
            annotated = render_results(results)
            if annotated is None:
                annotated = frame
            if show:
                cv2.imshow("MediScan", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    config = DetectionConfig(
        model_path=MODEL_PRESETS[args.model],
        confidence=args.conf,
        classes=args.classes,
    )
    detector = Detector(config)

    if args.image:
        run_image(detector, args.image, args.output)
        return

    run_webcam(detector, args.webcam or 0, args.show)


if __name__ == "__main__":
    main()
