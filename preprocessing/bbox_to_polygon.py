#!/usr/bin/env python3
"""Convert YOLO bbox labels to polygon labels with SAM2 box prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "preprocessing" else HERE
DEFAULT_SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_SAM_CKPT = ROOT / "models" / "sam2.1-hiera-large" / "sam2.1_hiera_large.pt"
METAL_SCORE_MARGIN = 0.08


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SAM2 bbox-to-polygon conversion.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--out-root", type=Path, default=ROOT / "datasets_seg")
    ap.add_argument("--sam-config", default=DEFAULT_SAM_CFG)
    ap.add_argument("--sam-ckpt", type=Path, default=DEFAULT_SAM_CKPT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reuse-plastic-from", type=Path, default=None)
    return ap.parse_args()


def read_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    if not label_path.exists():
        return []
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        boxes.append((cls, (cx - bw / 2.0) * width, (cy - bh / 2.0) * height, bw * width, bh * height))
    return boxes


def box_iou_mask(mask: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    height, width = mask.shape[:2]
    x, y, bw, bh = bbox
    x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x2, y2 = min(width, int(np.ceil(x + bw))), min(height, int(np.ceil(y + bh)))
    box = np.zeros((height, width), dtype=bool)
    if x2 > x1 and y2 > y1:
        box[y1:y2, x1:x2] = True
    union = np.logical_or(mask, box).sum()
    return float(np.logical_and(mask, box).sum() / union) if union else 0.0


def box_fill_ratio(mask: np.ndarray, bbox: tuple[float, float, float, float]) -> float:
    height, width = mask.shape[:2]
    x, y, bw, bh = bbox
    x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x2, y2 = min(width, int(np.ceil(x + bw))), min(height, int(np.ceil(y + bh)))
    box_area = max((x2 - x1) * (y2 - y1), 1)
    if x2 <= x1 or y2 <= y1:
        return 1.0
    return float(mask[y1:y2, x1:x2].sum() / box_area)


def choose_mask_index(cls: int, masks: np.ndarray, scores: np.ndarray, bbox: tuple[float, float, float, float]) -> int:
    masks_bool = [mask.astype(bool) for mask in masks]
    if cls != 0:
        best_idx = 0
        best_key = (-1.0, -1.0)
        for i, mask in enumerate(masks_bool):
            key = (box_iou_mask(mask, bbox), float(scores[i]))
            if key > best_key:
                best_key = key
                best_idx = i
        return best_idx

    valid = []
    for i, mask in enumerate(masks_bool):
        if int(mask.sum()) < 12:
            continue
        if box_iou_mask(mask, bbox) < 0.08:
            continue
        valid.append(i)
    if not valid:
        valid = list(range(len(masks_bool)))
    best_score = max(float(scores[i]) for i in valid)
    close = [i for i in valid if float(scores[i]) >= best_score - METAL_SCORE_MARGIN]
    return min(close, key=lambda i: (box_fill_ratio(masks_bool[i], bbox), -float(scores[i])))


def clip_mask_to_box(
    mask: np.ndarray,
    bbox: tuple[float, float, float, float],
    pad_ratio: float,
) -> np.ndarray:
    height, width = mask.shape[:2]
    x, y, w, h = bbox
    pad_x, pad_y = pad_ratio * w, pad_ratio * h
    x1, y1 = max(0, int(np.floor(x - pad_x))), max(0, int(np.floor(y - pad_y)))
    x2, y2 = min(width, int(np.ceil(x + w + pad_x))), min(height, int(np.ceil(y + h + pad_y)))
    clipped = np.zeros_like(mask, dtype=bool)
    clipped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return clipped


def mask_from_box(predictor, image_shape: tuple[int, int], bbox: tuple[float, float, float, float], cls: int) -> np.ndarray:
    x, y, w, h = bbox
    box = np.array([x, y, x + w, y + h], dtype=np.float32)
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    best_idx = choose_mask_index(cls, masks, scores, bbox)
    chosen = masks[best_idx].astype(bool)
    height, width = image_shape
    iou = box_iou_mask(chosen, bbox)
    if int(chosen.sum()) < 12 or iou < 0.08:
        fallback = np.zeros(image_shape, dtype=bool)
        x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
        x2, y2 = min(width, int(np.ceil(x + w))), min(height, int(np.ceil(y + h)))
        fallback[y1:y2, x1:x2] = True
        return fallback
    pad_ratio = 0.0 if cls == 0 else 0.12
    clipped = clip_mask_to_box(chosen, bbox, pad_ratio)
    return clipped if int(clipped.sum()) >= 12 else chosen


def mask_to_polygon(mask: np.ndarray, width: int, height: int) -> list[float] | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 8:
        return None
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, max(1.0, 0.008 * peri), True)
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        pts = contour.reshape(-1, 2)
    if len(pts) < 3:
        return None
    coords: list[float] = []
    for x, y in pts:
        coords.append(min(1.0, max(0.0, float(x) / width)))
        coords.append(min(1.0, max(0.0, float(y) / height)))
    return coords


def box_polygon(bbox: tuple[float, float, float, float], width: int, height: int) -> list[float]:
    x, y, w, h = bbox
    corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    coords: list[float] = []
    for px, py in corners:
        coords.append(min(1.0, max(0.0, px / width)))
        coords.append(min(1.0, max(0.0, py / height)))
    return coords


def write_progress(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)


def load_existing_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    args = parse_args()
    src = args.datasets / args.video
    out = args.out_root / args.video
    label_out = out / "labels" / "train"
    image_out = out / "images" / "train"
    label_out.mkdir(parents=True, exist_ok=True)
    image_out.parent.mkdir(parents=True, exist_ok=True)
    if not image_out.exists():
        image_out.symlink_to(src / "images" / "train")

    images = sorted((src / "images" / "train").glob("*.png"))
    labeled = []
    for path in images:
        label = src / "labels" / "train" / f"{path.stem}.txt"
        if label.exists() and label.read_text().strip():
            labeled.append(path)

    progress_path = out / "progress.json"
    done = 0
    write_progress(progress_path, {"video": args.video, "done": 0, "total": len(labeled), "status": "loading"})

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"{args.video}: loading SAM2 on {device}, labeled={len(labeled)}", flush=True)
    sam = build_sam2(args.sam_config, str(args.sam_ckpt), device=str(device))
    predictor = SAM2ImagePredictor(sam)

    fallbacks = 0
    polygons = 0
    reused_plastic = 0
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with torch.inference_mode(), amp:
        for path in labeled:
            out_label = label_out / f"{path.stem}.txt"
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"failed to read {path}")
            height, width = image.shape[:2]
            boxes = read_boxes(src / "labels" / "train" / f"{path.stem}.txt", width, height)
            if out_label.exists() and out_label.read_text().strip() and not args.overwrite:
                done += 1
                polygons += len(boxes)
                write_progress(progress_path, {"video": args.video, "done": done, "total": len(labeled), "status": "running", "polygons": polygons, "fallbacks": fallbacks})
                continue
            old_lines = []
            if args.reuse_plastic_from is not None:
                old_lines = load_existing_lines(args.reuse_plastic_from / args.video / "labels" / "train" / f"{path.stem}.txt")
            need_sam = any(cls == 0 for cls, *_ in boxes) or len(old_lines) != len(boxes)
            if need_sam:
                predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            lines = []
            for i, (cls, x, y, w, h) in enumerate(boxes):
                if cls != 0 and i < len(old_lines) and old_lines[i].split()[0] == str(cls):
                    lines.append(old_lines[i])
                    polygons += 1
                    reused_plastic += 1
                    continue
                mask = mask_from_box(predictor, (height, width), (x, y, w, h), cls)
                poly = mask_to_polygon(mask, width, height)
                if poly is None:
                    poly = box_polygon((x, y, w, h), width, height)
                    fallbacks += 1
                coords = " ".join(f"{v:.6f}" for v in poly)
                lines.append(f"{cls} {coords}")
                polygons += 1
            out_label.write_text("\n".join(lines) + "\n")
            done += 1
            if done % 10 == 0 or done == len(labeled):
                print(f"{args.video}: {done}/{len(labeled)} polygons={polygons} fallbacks={fallbacks} reused_plastic={reused_plastic}", flush=True)
            write_progress(progress_path, {"video": args.video, "done": done, "total": len(labeled), "status": "running", "polygons": polygons, "fallbacks": fallbacks, "reused_plastic": reused_plastic})

    (out / "data.yaml").write_text("names:\n  0: metal\n  1: plastic\npath: .\ntrain: images/train\n")
    summary = {"video": args.video, "labeled": len(labeled), "polygons": polygons, "fallbacks": fallbacks, "reused_plastic": reused_plastic}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_progress(progress_path, {"video": args.video, "done": done, "total": len(labeled), "status": "done", "polygons": polygons, "fallbacks": fallbacks, "reused_plastic": reused_plastic})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
