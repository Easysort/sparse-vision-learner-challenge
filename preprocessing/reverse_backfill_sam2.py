#!/usr/bin/env python3
"""Reverse-track existing labels 1-6 frames with SAM2 to find unlabeled objects."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch

from sam2.build_sam import build_sam2_video_predictor


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = {0: "metal", 1: "plastic"}
CLASS_COLORS = {0: (0, 165, 255), 1: (255, 180, 40)}
NEW_COLOR = (40, 40, 255)
GT_COLOR = (60, 200, 60)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="SAM2 reverse backfill for unlabeled objects.")
    ap.add_argument("--videos", nargs="+", default=["belt_01", "belt_02", "belt_03", "belt_04"])
    ap.add_argument("--dataset-root", type=Path, default=ROOT / "datasets")
    ap.add_argument("--frames-dir", type=Path, default=ROOT / "frames")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "reverse_sam_preview")
    ap.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--sam-ckpt", type=Path, default=ROOT / "models" / "sam2.1-hiera-large" / "sam2.1_hiera_large.pt")
    ap.add_argument("--reverse-frames", type=int, default=6)
    ap.add_argument("--chunk-size", type=int, default=36)
    ap.add_argument("--min-mask-area", type=int, default=60)
    ap.add_argument("--max-area-ratio", type=float, default=4.5)
    ap.add_argument("--min-area-ratio", type=float, default=0.18)
    ap.add_argument("--gt-iou", type=float, default=0.28)
    ap.add_argument("--gt-cover", type=float, default=0.50)
    ap.add_argument("--max-step-disp", type=float, default=240.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frame-start", type=int, default=0)
    ap.add_argument("--frame-end", type=int, default=-1, help="Inclusive end frame. -1 means last frame.")
    ap.add_argument("--max-preview-objects", type=int, default=48)
    return ap.parse_args()


def resolve_video_dirs(dataset_root: Path, video: str) -> tuple[Path, Path]:
    candidates = [
        dataset_root / video,
        dataset_root / "polygons" / video,
        dataset_root / "bbox" / video,
    ]
    for base in candidates:
        img = base / "images" / "train"
        lab = base / "labels" / "train"
        if img.is_dir() and lab.is_dir():
            return img, lab
    raise FileNotFoundError(f"Cannot find images/labels for {video} under {dataset_root}")


def frame_index_from_name(path: Path) -> int:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits[-6:] if len(digits) >= 6 else digits)


def list_frames(frames_dir: Path, image_dir: Path) -> list[Path]:
    jpgs = sorted(frames_dir.glob("*.jpg"))
    if jpgs:
        return jpgs
    pngs = sorted(image_dir.glob("*.png"))
    if pngs:
        return pngs
    raise FileNotFoundError(f"No frames in {frames_dir} or {image_dir}")


def load_label_objects(label_path: Path, hw: tuple[int, int]) -> list[dict]:
    h, w = hw
    if not label_path.exists():
        return []
    objs = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        cls = int(float(parts[0]))
        xs = np.array([float(v) for v in parts[1::2]], dtype=np.float32) * w
        ys = np.array([float(v) for v in parts[2::2]], dtype=np.float32) * h
        if xs.size < 3:
            continue
        poly = np.stack([xs, ys], axis=1)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        area = int(mask.sum())
        if area <= 0:
            continue
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max()), float(ys.max())
        objs.append(
            {
                "cls": cls,
                "poly": poly,
                "mask": mask.astype(bool),
                "area": area,
                "bbox": [x1, y1, x2, y2],
                "cx": 0.5 * (x1 + x2),
                "cy": 0.5 * (y1 + y2),
            }
        )
    return objs


def mask_to_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def mask_to_polygon(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if contour.shape[0] < 3:
        return []
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, max(1.0, 0.01 * peri), True)
    if approx.shape[0] < 3:
        approx = contour
    return [[float(p[0][0]), float(p[0][1])] for p in approx]


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def overlap_existing(mask: np.ndarray, gt_objs: list[dict], iou_thr: float, cover_thr: float) -> dict | None:
    area = float(mask.sum())
    if area <= 0:
        return None
    best = None
    for obj in gt_objs:
        inter = float(np.logical_and(mask, obj["mask"]).sum())
        if inter <= 0:
            continue
        iou = inter / float(np.logical_or(mask, obj["mask"]).sum())
        cover = inter / area
        if iou >= iou_thr or cover >= cover_thr:
            score = max(iou, cover)
            if best is None or score > best["score"]:
                best = {"score": score, "iou": iou, "cover": cover, "cls": obj["cls"]}
    return best


def logits_to_mask(mask_logit: torch.Tensor) -> np.ndarray:
    mask = mask_logit.detach().float().cpu().numpy()
    if mask.ndim == 3:
        mask = mask[0]
    return mask > 0.0


def prepare_chunk_dir(frame_paths: list[Path], start: int, end: int, chunk_dir: Path) -> None:
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for local_idx, frame_idx in enumerate(range(start, end)):
        src = frame_paths[frame_idx]
        dst = chunk_dir / f"{local_idx:06d}.jpg"
        if src.suffix.lower() in {".jpg", ".jpeg"}:
            dst.symlink_to(src.resolve())
        else:
            img = cv2.imread(str(src), cv2.IMREAD_COLOR)
            cv2.imwrite(str(dst), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def chunk_ranges(num_frames: int, chunk_size: int, overlap: int, start: int, end: int) -> list[tuple[int, int]]:
    ranges = []
    cur = start
    last = end + 1
    stride = max(1, chunk_size - overlap)
    while cur < last:
        chunk_end = min(last, cur + chunk_size)
        ranges.append((cur, chunk_end))
        if chunk_end >= last:
            break
        cur += stride
    return ranges


def draw_poly(img: np.ndarray, poly: np.ndarray | list, color: tuple[int, int, int], thickness: int = 2) -> None:
    pts = np.round(np.asarray(poly, dtype=np.float32)).astype(np.int32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    cv2.polylines(img, [pts], True, color, thickness, cv2.LINE_AA)


def crop_with_context(img: np.ndarray, bbox: list[float], pad: float = 0.8, out_size: int = 160) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = max(bw, bh) * (1.0 + pad)
    xa, ya = int(round(cx - side / 2)), int(round(cy - side / 2))
    xb, yb = int(round(cx + side / 2)), int(round(cy + side / 2))
    xa, ya = max(0, xa), max(0, ya)
    xb, yb = min(w, xb), min(h, yb)
    crop = img[ya:yb, xa:xb]
    if crop.size == 0:
        crop = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def put_label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def nms_new(items: list[dict], iou_thr: float = 0.45) -> list[dict]:
    items = sorted(items, key=lambda x: (x["area"], -x["back_steps"]), reverse=True)
    kept: list[dict] = []
    for item in items:
        mask = item["mask"]
        if any(mask_iou(mask, k["mask"]) >= iou_thr for k in kept):
            continue
        kept.append(item)
    return kept


def process_video(
    video: str,
    predictor,
    args: argparse.Namespace,
    amp_ctx,
) -> dict:
    image_dir, label_dir = resolve_video_dirs(args.dataset_root, video)
    frame_paths = list_frames(args.frames_dir / video, image_dir)
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise RuntimeError(f"Failed to read {frame_paths[0]}")
    hw = first.shape[:2]
    h, w = hw
    n_frames = len(frame_paths)
    frame_end = n_frames - 1 if args.frame_end < 0 else min(args.frame_end, n_frames - 1)
    frame_start = max(0, args.frame_start)

    labels: dict[int, list[dict]] = {}
    labeled_frames = []
    for idx in range(n_frames):
        lab_path = label_dir / f"frame_{idx:06d}.txt"
        objs = load_label_objects(lab_path, hw)
        labels[idx] = objs
        if lab_path.exists():
            labeled_frames.append(idx)

    out_video = args.out_dir / video
    out_video.mkdir(parents=True, exist_ok=True)
    chunk_root = out_video / "_chunks"
    chunk_root.mkdir(parents=True, exist_ok=True)

    recovered: dict[int, list[dict]] = defaultdict(list)
    stats = {
        "video": video,
        "frames": n_frames,
        "labeled_frames": len(labeled_frames),
        "seed_frames": 0,
        "seed_objects": 0,
        "raw_reverse_masks": 0,
        "kept_new": 0,
        "rejected_overlap": 0,
        "rejected_area": 0,
        "rejected_drift": 0,
        "rejected_empty": 0,
    }

    ranges = chunk_ranges(n_frames, args.chunk_size, args.reverse_frames, frame_start, frame_end)
    print(f"{video}: frames={n_frames} labeled={len(labeled_frames)} chunks={len(ranges)}", flush=True)

    processed_seeds: set[tuple[int, int]] = set()

    with amp_ctx:
        for chunk_i, (start, end) in enumerate(ranges):
            chunk_dir = chunk_root / f"{start:06d}_{end:06d}"
            prepare_chunk_dir(frame_paths, start, end, chunk_dir)
            state = predictor.init_state(str(chunk_dir), offload_video_to_cpu=True, offload_state_to_cpu=True)

            seed_frames = [f for f in labeled_frames if start <= f < end and frame_start <= f <= frame_end]
            for seed_frame in seed_frames:
                objs = labels[seed_frame]
                if not objs:
                    continue
                # Reverse only if at least one of the previous 1-6 frames exists.
                if seed_frame <= 0:
                    continue
                local_seed = seed_frame - start
                # Keep reverse window inside this chunk.
                max_back = min(args.reverse_frames, local_seed, seed_frame)
                if max_back <= 0:
                    continue

                predictor.reset_state(state)
                seed_meta = {}
                for obj_id, obj in enumerate(objs, start=1):
                    key = (seed_frame, obj_id)
                    if key in processed_seeds:
                        continue
                    predictor.add_new_mask(state, local_seed, obj_id, obj["mask"])
                    seed_meta[obj_id] = obj
                    processed_seeds.add(key)
                if not seed_meta:
                    continue
                stats["seed_frames"] += 1
                stats["seed_objects"] += len(seed_meta)

                for local_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                    state,
                    start_frame_idx=local_seed,
                    max_frame_num_to_track=max_back,
                    reverse=True,
                ):
                    frame_idx = start + int(local_idx)
                    if frame_idx == seed_frame:
                        continue
                    back_steps = seed_frame - frame_idx
                    if back_steps < 1 or back_steps > args.reverse_frames:
                        continue
                    for i, obj_id in enumerate(obj_ids):
                        obj_id = int(obj_id)
                        seed = seed_meta.get(obj_id)
                        if seed is None:
                            continue
                        mask = logits_to_mask(mask_logits[i])
                        stats["raw_reverse_masks"] += 1
                        area = int(mask.sum())
                        bbox = mask_to_bbox(mask)
                        if bbox is None or area < args.min_mask_area:
                            stats["rejected_empty"] += 1
                            continue
                        ratio = area / max(seed["area"], 1)
                        if ratio < args.min_area_ratio or ratio > args.max_area_ratio:
                            stats["rejected_area"] += 1
                            continue
                        cx = 0.5 * (bbox[0] + bbox[2])
                        cy = 0.5 * (bbox[1] + bbox[3])
                        disp = ((cx - seed["cx"]) ** 2 + (cy - seed["cy"]) ** 2) ** 0.5
                        if disp > args.max_step_disp * back_steps + 40:
                            stats["rejected_drift"] += 1
                            continue
                        hit = overlap_existing(mask, labels[frame_idx], args.gt_iou, args.gt_cover)
                        if hit is not None:
                            stats["rejected_overlap"] += 1
                            continue
                        poly = mask_to_polygon(mask)
                        if len(poly) < 3:
                            stats["rejected_empty"] += 1
                            continue
                        recovered[frame_idx].append(
                            {
                                "cls": int(seed["cls"]),
                                "seed_frame": seed_frame,
                                "seed_obj": obj_id,
                                "back_steps": back_steps,
                                "area": area,
                                "bbox": bbox,
                                "cx": cx,
                                "cy": cy,
                                "poly": poly,
                                "mask": mask,
                                "seed_bbox": seed["bbox"],
                                "seed_poly": seed["poly"].tolist(),
                            }
                        )

            print(
                f"  {video} chunk {chunk_i + 1}/{len(ranges)} frames={start}-{end - 1} "
                f"new_frames={sum(1 for f, items in recovered.items() if items)}",
                flush=True,
            )
            del state
            torch.cuda.empty_cache()
            shutil.rmtree(chunk_dir, ignore_errors=True)

    # Deduplicate overlapping recoveries on the same frame.
    final_by_frame: dict[int, list[dict]] = {}
    for frame_idx, items in recovered.items():
        kept = nms_new(items)
        if kept:
            final_by_frame[frame_idx] = kept
            stats["kept_new"] += len(kept)

    serializable = []
    yolo_dir = out_video / "proposed_labels"
    yolo_dir.mkdir(parents=True, exist_ok=True)
    for frame_idx in sorted(final_by_frame):
        frame_items = []
        lines = []
        for item in final_by_frame[frame_idx]:
            rec = {
                "cls": item["cls"],
                "class_name": CLASS_NAMES.get(item["cls"], str(item["cls"])),
                "seed_frame": item["seed_frame"],
                "seed_obj": item["seed_obj"],
                "back_steps": item["back_steps"],
                "area": item["area"],
                "bbox": item["bbox"],
                "poly": item["poly"],
            }
            frame_items.append(rec)
            coords = []
            for x, y in item["poly"]:
                coords.append(f"{x / w:.6f}")
                coords.append(f"{y / h:.6f}")
            lines.append(f"{item['cls']} " + " ".join(coords))
        serializable.append({"frame_index": frame_idx, "objects": frame_items})
        (yolo_dir / f"frame_{frame_idx:06d}.txt").write_text("\n".join(lines) + "\n")

    (out_video / "new_objects.json").write_text(json.dumps(serializable, indent=2) + "\n")
    stats["frames_with_new"] = len(final_by_frame)
    stats["new_metal"] = sum(1 for items in final_by_frame.values() for it in items if it["cls"] == 0)
    stats["new_plastic"] = sum(1 for items in final_by_frame.values() for it in items if it["cls"] == 1)
    (out_video / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")

    render_previews(video, frame_paths, labels, final_by_frame, out_video, args)
    shutil.rmtree(chunk_root, ignore_errors=True)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def render_previews(
    video: str,
    frame_paths: list[Path],
    labels: dict[int, list[dict]],
    final_by_frame: dict[int, list[dict]],
    out_video: Path,
    args: argparse.Namespace,
) -> None:
    preview_dir = out_video / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    if not final_by_frame:
        blank = np.full((240, 720, 3), 30, dtype=np.uint8)
        put_label(blank, f"{video}: no new objects found", (20, 120), (220, 220, 220))
        cv2.imwrite(str(preview_dir / "00_none.jpg"), blank)
        return

    # Full-frame overlays for frames with the most new objects.
    ranked_frames = sorted(final_by_frame, key=lambda f: len(final_by_frame[f]), reverse=True)
    overlay_paths = []
    for rank, frame_idx in enumerate(ranked_frames[:8]):
        img = cv2.imread(str(frame_paths[frame_idx]), cv2.IMREAD_COLOR)
        vis = img.copy()
        for obj in labels.get(frame_idx, []):
            draw_poly(vis, obj["poly"], GT_COLOR, 2)
        for obj in final_by_frame[frame_idx]:
            draw_poly(vis, obj["poly"], NEW_COLOR, 2)
            x1, y1, _, _ = [int(v) for v in obj["bbox"]]
            put_label(
                vis,
                f"NEW {CLASS_NAMES.get(obj['cls'], obj['cls'])} <-{obj['seed_frame']}",
                (max(4, x1), max(16, y1 - 4)),
                NEW_COLOR,
            )
        header = np.full((36, vis.shape[1], 3), 20, dtype=np.uint8)
        put_label(
            header,
            f"{video} frame {frame_idx:06d}  green=existing  red=new reverse  n_new={len(final_by_frame[frame_idx])}",
            (10, 24),
            (240, 240, 240),
        )
        canvas = np.vstack([header, vis])
        path = preview_dir / f"overlay_{rank:02d}_f{frame_idx:06d}.jpg"
        cv2.imwrite(str(path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        overlay_paths.append(path)

    # Object strips: seed crop + recovered earlier crops.
    objects = []
    for frame_idx, items in final_by_frame.items():
        for item in items:
            objects.append((frame_idx, item))
    objects.sort(key=lambda x: (x[1]["back_steps"], -x[1]["area"]), reverse=True)
    objects = objects[: args.max_preview_objects]

    cell = 160
    rows = []
    for frame_idx, item in objects:
        seed_img = cv2.imread(str(frame_paths[item["seed_frame"]]), cv2.IMREAD_COLOR)
        new_img = cv2.imread(str(frame_paths[frame_idx]), cv2.IMREAD_COLOR)
        seed_vis = seed_img.copy()
        new_vis = new_img.copy()
        draw_poly(seed_vis, item["seed_poly"], GT_COLOR, 2)
        draw_poly(new_vis, item["poly"], NEW_COLOR, 2)
        seed_crop = crop_with_context(seed_vis, item["seed_bbox"])
        new_crop = crop_with_context(new_vis, item["bbox"])
        strip = np.full((cell + 28, cell * 2 + 12, 3), 18, dtype=np.uint8)
        strip[28 : 28 + cell, 0:cell] = seed_crop
        strip[28 : 28 + cell, cell + 12 : cell + 12 + cell] = new_crop
        put_label(
            strip,
            f"{CLASS_NAMES.get(item['cls'], item['cls'])} seed {item['seed_frame']:06d} -> {frame_idx:06d} (-{item['back_steps']})",
            (6, 18),
            (230, 230, 230),
        )
        rows.append(strip)

    cols = 3
    if rows:
        while len(rows) % cols:
            rows.append(np.full_like(rows[0], 18))
        grid_rows = []
        for i in range(0, len(rows), cols):
            grid_rows.append(np.hstack(rows[i : i + cols]))
        grid = np.vstack(grid_rows)
        cv2.imwrite(str(preview_dir / "objects_grid.jpg"), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # Contact sheet of overlay frames.
    if overlay_paths:
        thumbs = []
        for path in overlay_paths[:6]:
            im = cv2.imread(str(path))
            thumbs.append(cv2.resize(im, (640, 360)))
        while len(thumbs) % 2:
            thumbs.append(np.zeros_like(thumbs[0]))
        sheet_rows = [np.hstack(thumbs[i : i + 2]) for i in range(0, len(thumbs), 2)]
        cv2.imwrite(str(preview_dir / "overlay_sheet.jpg"), np.vstack(sheet_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    print("loading SAM2 video predictor", flush=True)
    predictor = build_sam2_video_predictor(args.sam_config, str(args.sam_ckpt), device=str(device))
    summaries = []
    for video in args.videos:
        summaries.append(process_video(video, predictor, args, amp_ctx))
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print("done", json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
