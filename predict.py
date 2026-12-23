#!/usr/bin/env python3
"""Inference entrypoint for the Easysort ML assignment.

Replace `detect_frame` (or load your own model/tracker) while keeping this CLI
interface intact so we can run your submission on the hidden 2-minute test video:

    python predict.py --video data/val.mp4 --output predictions_val.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def detect_frame(frame_bgr: np.ndarray, frame_index: int) -> list[dict]:
    """Run your metal/plastic detector on a single BGR video frame.

    Return a list of detections for this frame, each a dict:
        {
            "frame_index": frame_index,
            "class": "metal" | "plastic",
            "bbox": [x, y, w, h],   # top-left x, y, width, height in pixels
            "score": float,          # confidence in [0.0, 1.0]
        }
    """
    _ = (frame_bgr, frame_index)
    # TODO: replace this stub with your model / tracker.
    return []


def run_video(video_path: Path, output_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    predictions: list[dict] = []
    frame_index = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detect_frame(frame, frame_index)
        predictions.extend(dets)
        frame_index += 1

    cap.release()
    elapsed = time.perf_counter() - t0
    fps = frame_index / elapsed if elapsed > 0 else 0.0

    payload = {
        "video": video_path.name,
        "num_frames": frame_index,
        "predictions": predictions,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    print(
        f"Processed {frame_index} frames from {video_path.name} in {elapsed:.2f}s "
        f"({fps:.1f} fps) -> {len(predictions)} detections saved to {output_path}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run metal/plastic detection on a conveyor belt video.")
    ap.add_argument("--video", type=Path, required=True, help="Input MP4 video path")
    ap.add_argument("--output", type=Path, required=True, help="Output predictions JSON path")
    args = ap.parse_args()
    run_video(args.video, args.output)


if __name__ == "__main__":
    main()
