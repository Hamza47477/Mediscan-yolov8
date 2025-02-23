MediScan
========

Small object-detection demo built with OpenCV and YOLOv8. It can run on a single image or a webcam stream and optionally save annotated output frames.

Quick start:

```bash
pip install -r requirements.txt
python main.py --image path/to/image.jpg
python main.py --webcam 0 --show
```

Useful flags:

- `--model` to pick a YOLOv8 checkpoint, defaulting to `yolov8n.pt`
- `--conf` to adjust confidence filtering
- `--classes` to restrict detection to specific class ids
- `--output` to save annotated results


## January notes
- The project supports image and webcam sources.
- Image mode prints the detection results and can save an annotated output image.
- Webcam mode opens a stream and closes with the `q` key.

## Troubleshooting
- Install dependencies before running the demo.
- `scripts/smoke_check.py` verifies the package imports cleanly.
