#!/usr/bin/env python3
"""Run metal/plastic detection on a conveyor belt video.

Offline centroid tracking: strong boxes seed tracks, weak boxes support them.
Estimate local motion, vote on class and recover missing boxes in both directions.

    python predict.py --video data/val.mp4 --output predictions_val.json --model models/yolo26s.pt
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
_MODEL = None
_IMGSZ = 1280
_CONF = 0.25
_DEVICE = "0"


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
    if _MODEL is None:
        return []

    results = _MODEL.predict(
        source=frame_bgr,
        imgsz=_IMGSZ,
        conf=_CONF,
        device=_DEVICE,
        verbose=False,
    )
    out: list[dict] = []
    if not results:
        return out
    names = results[0].names
    boxes = results[0].boxes
    if boxes is None:
        return out
    for box in boxes:
        cls_id = int(box.cls.item())
        label = str(names.get(cls_id, cls_id)).lower().strip()
        if label not in ("metal", "plastic"):
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue
        out.append(
            {
                "frame_index": frame_index,
                "class": label,
                "bbox": [x1, y1, w, h],
                "score": float(box.conf.item()),
            }
        )
    return out


def _center(bbox: list[float]) -> tuple[float, float]:
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def _clip_box(bbox: list[float], frame_width: int, frame_height: int) -> list[float] | None:
    x, y, w, h = bbox
    x1 = max(0.0, x)
    y1 = max(0.0, y)
    x2 = min(float(frame_width), x + w)
    y2 = min(float(frame_height), y + h)
    nw, nh = x2 - x1, y2 - y1
    if nw < 2.0 or nh < 2.0:
        return None
    return [x1, y1, nw, nh]


def _motion_samples(by_frame, width, height):
    """One leftward speed estimate per frame pair, independent of class jitter."""
    samples = {}
    for i, current in by_frame.items():
        pairs = []
        for j, a in enumerate(by_frame.get(i - 1, [])):
            x, y = _center(a["bbox"])
            for k, b in enumerate(current):
                xx, yy = _center(b["bbox"])
                # Broad physical limits for these 4 fps conveyor videos.
                if .04 * width <= x - xx <= .30 * width and abs(y - yy) <= .03 * height:
                    size_error = sum(abs(u-v) for u, v in zip(a["bbox"][2:], b["bbox"][2:]))
                    pairs.append((abs(y - yy) + .25 * size_error, j, k, x - xx))
        used_a, used_b, steps = set(), set(), []
        for _, j, k, dx in sorted(pairs):
            if j not in used_a and k not in used_b:
                used_a.add(j)
                used_b.add(k)
                steps.append(dx)
        if steps:
            samples[i] = median(steps)
    return samples


def estimate_belt_speed(
    detections: list[dict],
    frame_width: int,
    frame_height: int,
) -> float:
    """Estimate leftward belt speed in pixels per frame from centroid matches."""
    by_frame = defaultdict(list)
    for d in detections:
        by_frame[d["frame_index"]].append(d)
    samples = _motion_samples(by_frame, frame_width, frame_height)
    return median(samples.values()) if samples else 0.0


def _belt_positions(by_frame, width, height, count, speed):
    """Cumulative displacement: differences also work across gaps and in reverse."""
    samples = _motion_samples(by_frame, width, height) if speed is None else {}
    fallback = speed if speed is not None else (median(samples.values()) if samples else 0)
    positions = [0.]
    for i in range(1, count):
        recent = [samples[j] for j in range(i-2, i+1) if j in samples]
        step = median(recent) if recent else fallback
        if len(recent) < 2 and abs(step - fallback) > .35 * fallback:
            step = fallback
        positions.append(positions[-1] + step)
    return positions


def _associate_tracks(by_frame, positions, high_conf, height):
    """Match strong boxes first, then weak ones. Revisit unused weak entry boxes."""
    tracks = []
    unused = defaultdict(list)
    for reverse in (False, True):
        starts = defaultdict(list)
        if reverse:
            for track in tracks:
                starts[track[0]["frame_index"]].append(track)
        active = []
        for i in sorted(by_frame, reverse=reverse):
            end = 0 if reverse else -1
            active = [t for t in active if abs(i - t[end]["frame_index"]) <= 3]
            dets = unused[i] if reverse else by_frame[i]
            pairs = []
            for j, track in enumerate(active):
                prev = track[end]
                f = prev["frame_index"]
                dx = positions[f] - positions[i]
                x, y = _center(prev["bbox"])
                for k, d in enumerate(dets):
                    xx, yy = _center(d["bbox"])
                    ex, ey = abs(xx - x - dx), abs(yy - y)
                    if ex > min(.35 * abs(dx), 60) or ey > .03 * height:
                        continue
                    pairs.append((d["score"] < high_conf, ex + 2*ey, j, k))
            used_t, used_d = set(), set()
            for _, _, j, k in sorted(pairs):
                if j in used_t or k in used_d:
                    continue
                used_t.add(j)
                used_d.add(k)
                if reverse:
                    active[j].insert(0, dets[k])
                else:
                    active[j].append(dets[k])
            if reverse:
                active.extend(starts[i])
                continue
            for k, d in enumerate(dets):
                if k in used_d:
                    continue
                if d["score"] >= high_conf:
                    track = [d]
                    tracks.append(track)
                    active.append(track)
                else:
                    unused[i].append(d)
    return [t for t in tracks if len(t) >= 2]


def _vote_class(obs: list[dict]) -> str:
    scores = {"metal": 0.0, "plastic": 0.0}
    for det in obs:
        label = str(det["class"])
        if label in scores:
            scores[label] += float(det.get("score", 1.0))
    if scores["metal"] == 0.0 and scores["plastic"] == 0.0:
        return str(obs[-1]["class"])
    return "metal" if scores["metal"] >= scores["plastic"] else "plastic"


def _interp_box(a: list[float], b: list[float], t: float) -> list[float]:
    return [float(x + (y - x) * t) for x, y in zip(a, b)]


def _covered(existing: list[dict], bbox: list[float]) -> bool:
    x, y = _center(bbox)
    for other in existing:
        xx, yy = _center(other["bbox"])
        if abs(xx - x) < .5 * bbox[2] and abs(yy - y) < .5 * bbox[3]:
            return True
    return False


def track_and_fill(
    detections: list[dict],
    frame_width: int,
    frame_height: int,
    num_frames: int,
    speed: float | None = None,
    *,
    high_conf: float = .25,
    low_conf: float = .10,
) -> list[dict]:
    """Use local motion unless an explicit calibrated speed is supplied."""
    if not 0 <= low_conf <= high_conf <= 1:
        raise ValueError("Expected 0 <= low_conf <= high_conf <= 1")
    by_frame = defaultdict(list)
    for d in detections:
        if d["score"] >= low_conf and 0 <= d["frame_index"] < num_frames:
            by_frame[d["frame_index"]].append(d)
    if not by_frame:
        return []
    positions = _belt_positions(by_frame, frame_width, frame_height, num_frames, speed)
    if positions[-1] <= 0:
        return [dict(d) for i in sorted(by_frame) for d in by_frame[i] if d["score"] >= high_conf]

    confirmed = defaultdict(list)
    proposals = []
    for obs in _associate_tracks(by_frame, positions, high_conf, frame_height):
        voted = _vote_class(obs)
        for det in obs:
            confirmed[det["frame_index"]].append({**det, "class": voted})
        vertical = []
        for a, b in zip(obs, obs[1:]):
            start, stop = a["frame_index"], b["frame_index"]
            vertical.append((_center(b["bbox"])[1] - _center(a["bbox"])[1]) / (stop - start))
            for i in range(start + 1, stop):
                t = (positions[i] - positions[start]) / (positions[stop] - positions[start])
                box = _interp_box(a["bbox"], b["bbox"], t)
                proposals.append((i, voted, box, .9 * min(a["score"], b["score"])))

        # Follow the measured displacement up to each edge, never past the video.
        vy = median(vertical)
        for anchor, direction in ((obs[0], -1), (obs[-1], 1)):
            f = anchor["frame_index"]
            x, y, w, h = anchor["bbox"]
            for i in range(f + direction, -1 if direction < 0 else num_frames, direction):
                box = [x + positions[f] - positions[i], y + vy * (i - f), w, h]
                clipped = _clip_box(box, frame_width, frame_height)
                if clipped is None:
                    break
                proposals.append((i, voted, clipped, anchor["score"] * .92 ** abs(i - f)))

    # Prefer observations, then the strongest proposal if two fragments overlap.
    for i, label, box, score in sorted(proposals, key=lambda p: -p[3]):
        if _covered(confirmed[i], box):
            continue
        confirmed[i].append({"frame_index": i, "class": label, "bbox": box, "score": score})

    # Keep strong one-frame detections that never formed a track.
    for i, dets in by_frame.items():
        for det in dets:
            if det["score"] < high_conf or _covered(confirmed[i], det["bbox"]):
                continue
            confirmed[i].append(dict(det))

    # If a neighbor frame already saw the object, shift it onto the empty current frame.
    seeds = [(i, dict(det)) for i, group in confirmed.items() for det in group]
    for i, det in seeds:
        for j in (i - 1, i + 1):
            if not 0 <= j < num_frames:
                continue
            box = [
                det["bbox"][0] + positions[i] - positions[j],
                det["bbox"][1],
                det["bbox"][2],
                det["bbox"][3],
            ]
            clipped = _clip_box(box, frame_width, frame_height)
            if clipped is None or _covered(confirmed[j], clipped):
                continue
            confirmed[j].append(
                {
                    "frame_index": j,
                    "class": det["class"],
                    "bbox": clipped,
                    "score": float(det["score"]) * 0.92,
                }
            )
    return sorted((d for group in confirmed.values() for d in group),
                  key=lambda d: (d["frame_index"], -d["score"]))


def load_detector(model_path: Path, imgsz: int, conf: float, device: str) -> None:
    """Load a YOLO weight into the module-level detector used by detect_frame."""
    global _MODEL, _IMGSZ, _CONF, _DEVICE
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is required to run --model") from exc
    resolved = model_path if model_path.exists() else ROOT / "models" / model_path.name
    if not resolved.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    _MODEL = YOLO(str(resolved))
    _IMGSZ = imgsz
    _CONF = conf
    _DEVICE = device


def run_video(video_path: Path, output_path: Path, use_track: bool = True, high_conf: float = .25) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_detections: list[dict] = []
    frame_index = 0
    t0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_detections.extend(detect_frame(frame, frame_index))
        frame_index += 1

    cap.release()

    if use_track:
        speed = estimate_belt_speed(raw_detections, frame_width, frame_height)
        predictions = track_and_fill(
            raw_detections,
            frame_width=frame_width,
            frame_height=frame_height,
            num_frames=frame_index,
            high_conf=high_conf,
            low_conf=_CONF,
        )
        expected = int(round(frame_width / speed)) if speed > 1.0 else 0
        print(
            f"Median speed {speed:.1f} px/frame, typical crossing "
            f"{expected} frames, candidates {len(raw_detections)} -> output {len(predictions)}"
        )
    else:
        predictions = raw_detections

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
    ap.add_argument("--model", type=Path, default=None, help="YOLO weight path. If omitted, detect_frame stays a stub.")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25, help="Track seed threshold or raw detection cutoff")
    ap.add_argument("--low-conf", type=float, help="Weak match cutoff (default: min(0.10, conf/2))")
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-track", action="store_true", help="Write raw detector boxes without centroid fill.")
    args = ap.parse_args()
    low = args.low_conf if args.low_conf is not None else min(.10, args.conf / 2)
    if not 0 <= low <= args.conf <= 1:
        ap.error("Expected 0 <= --low-conf <= --conf <= 1")
    if args.model is not None:
        load_detector(args.model, args.imgsz, args.conf if args.no_track else low, args.device)
    run_video(args.video, args.output, use_track=not args.no_track, high_conf=args.conf)


if __name__ == "__main__":
    main()
