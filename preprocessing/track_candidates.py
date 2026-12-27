#!/usr/bin/env python3
"""Track kept SAM2/DINOv2 candidates with SAM2 video propagation."""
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
from PIL import Image

from sam2.build_sam import build_sam2_video_predictor

from generate_candidates import (
    DEFAULT_DINO,
    DEFAULT_GALLERY,
    DEFAULT_SAM_CFG,
    DEFAULT_SAM_CKPT,
    GalleryClassifier,
    apply_mask_fill,
    crop_with_context,
    recover_mask,
)


ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track kept metal/plastic candidates with SAM2.")
    ap.add_argument("--videos", nargs="+", default=["belt_01", "belt_02", "belt_03", "belt_04"])
    ap.add_argument("--candidates-dir", type=Path, default=ROOT / "candidates")
    ap.add_argument("--frames-dir", type=Path, default=ROOT / "frames")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "tracks")
    ap.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY)
    ap.add_argument("--dino-model", type=Path, default=DEFAULT_DINO)
    ap.add_argument("--sam-config", default=DEFAULT_SAM_CFG)
    ap.add_argument("--sam-ckpt", type=Path, default=DEFAULT_SAM_CKPT)
    ap.add_argument("--chunk-size", type=int, default=120)
    ap.add_argument("--overlap", type=int, default=16)
    ap.add_argument("--iou-merge", type=float, default=0.50)
    ap.add_argument("--min-mask-area", type=int, default=80)
    ap.add_argument("--unlike-patience", type=int, default=3)
    ap.add_argument("--pad-ratio", type=float, default=0.40)
    ap.add_argument("--image-size", type=int, default=518)
    ap.add_argument("--edge-margin", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def chunk_ranges(num_frames: int, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if num_frames <= 0:
        return []
    stride = max(1, chunk_size - overlap)
    ranges = []
    start = 0
    while start < num_frames:
        end = min(num_frames, start + chunk_size)
        ranges.append((start, end))
        if end >= num_frames:
            break
        start += stride
    return ranges


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter / union)


def mask_to_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]


def touches_border(bbox: list[float], hw: tuple[int, int], margin: int) -> bool:
    h, w = hw
    x, y, bw, bh = bbox
    return x <= margin or y <= margin or (x + bw) >= (w - margin) or (y + bh) >= (h - margin)


def candidate_mask(cand: dict, candidates_dir: Path, frame_hw: tuple[int, int]) -> np.ndarray:
    h, w = frame_hw
    full = np.zeros((h, w), dtype=bool)
    crop_path = candidates_dir / cand["crop_path"]
    crop = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
    if crop is not None and "crop_xywh" in cand:
        local = recover_mask(crop).astype(bool)
        x, y, cw, ch = [int(v) for v in cand["crop_xywh"]]
        x2, y2 = min(w, x + cw), min(h, y + ch)
        local = local[: y2 - y, : x2 - x]
        full[y:y2, x:x2] = local
    if full.any():
        return full
    x, y, bw, bh = [int(round(v)) for v in cand["bbox"]]
    x2, y2 = min(w, x + max(1, bw)), min(h, y + max(1, bh))
    full[max(0, y) : y2, max(0, x) : x2] = True
    return full


def prepare_chunk_dir(frames_dir: Path, start: int, end: int, chunk_dir: Path) -> None:
    if chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for local_idx, frame_idx in enumerate(range(start, end)):
        src = frames_dir / f"{frame_idx:06d}.jpg"
        dst = chunk_dir / f"{local_idx:06d}.jpg"
        if not src.exists():
            raise FileNotFoundError(src)
        dst.symlink_to(src.resolve())


def logits_to_mask(mask_logit: torch.Tensor) -> np.ndarray:
    mask = mask_logit.detach().float().cpu().numpy()
    if mask.ndim == 3:
        mask = mask[0]
    return mask > 0.0


class Track:
    def __init__(self, track_id: int, pred: str, score: float):
        self.track_id = track_id
        self.pred = pred
        self.score = score
        self.frames: dict[int, dict] = {}
        self.unlike_run = 0
        self.alive = True
        self.seed_frame: int | None = None

    def add_obs(self, frame_idx: int, mask: np.ndarray, bbox: list[float], area: int) -> None:
        prev = self.frames.get(frame_idx)
        if prev is None or area >= prev["area"]:
            self.frames[frame_idx] = {
                "frame_index": frame_idx,
                "bbox": bbox,
                "area": int(area),
                "mask": mask,
            }


def classify_mask(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    clf: GalleryClassifier,
    args: argparse.Namespace,
    keep_args: argparse.Namespace,
) -> dict:
    bbox = mask_to_bbox(mask)
    if bbox is None:
        return {"keep": False, "reason": "empty", "pred": "unknown", "max_sim": 0.0, "vote": 0, "margin": 0.0}
    crop_bgr, crop_box = crop_with_context(frame_bgr, bbox, args.pad_ratio)
    filled = apply_mask_fill(crop_bgr, mask, crop_box)
    # Keep DINOv2 in float32 so gallery matching stays consistent with the
    # offline features. SAM2 tracking needs CUDA autocast separately.
    amp_off = (
        torch.autocast(device_type=clf.device.type, enabled=False)
        if clf.device.type == "cuda"
        else nullcontext()
    )
    with amp_off:
        feat = clf.encode([Image.fromarray(cv2.cvtColor(filled, cv2.COLOR_BGR2RGB))])[0]
    return clf.classify(feat, keep_args.min_vote, keep_args.min_class_sim, keep_args.min_margin)


def update_track_with_mask(
    track: Track,
    frame_idx: int,
    mask: np.ndarray,
    frame_bgr: np.ndarray,
    clf: GalleryClassifier,
    args: argparse.Namespace,
    keep_args: argparse.Namespace,
) -> None:
    if not track.alive:
        return
    area = int(mask.sum())
    bbox = mask_to_bbox(mask)
    if bbox is None or area < args.min_mask_area:
        track.alive = False
        return
    if touches_border(bbox, frame_bgr.shape[:2], args.edge_margin):
        track.add_obs(frame_idx, mask, bbox, area)
        track.alive = False
        return
    decision = classify_mask(frame_bgr, mask, clf, args, keep_args)
    like = (
        decision["pred"] in {"metal", "plastic"}
        and decision["max_sim"] >= clf.reject_threshold
        and decision["vote"] >= keep_args.min_vote
        and decision["margin"] >= 0.04
    )
    if like:
        track.unlike_run = 0
        if decision["pred"] == track.pred:
            track.score = max(track.score, float(decision["max_sim"]))
    else:
        track.unlike_run += 1
        if track.unlike_run >= args.unlike_patience:
            track.alive = False
            return
    track.add_obs(frame_idx, mask, bbox, area)


def best_match(mask: np.ndarray, tracks: dict[int, Track], frame_idx: int, iou_thresh: float) -> int | None:
    best_id = None
    best_iou = iou_thresh
    for track_id, track in tracks.items():
        obs = track.frames.get(frame_idx)
        if obs is None or "mask" not in obs:
            continue
        iou = mask_iou(mask, obs["mask"])
        if iou >= best_iou:
            best_iou = iou
            best_id = track_id
    return best_id


def propagate_and_record(
    predictor,
    state,
    tracks: dict[int, Track],
    start_local: int,
    reverse: bool,
    chunk_start: int,
    frames_dir: Path,
    clf: GalleryClassifier,
    args: argparse.Namespace,
    keep_args: argparse.Namespace,
    video_name: str,
) -> None:
    if not state["obj_ids"]:
        return
    for local_idx, obj_ids, mask_logits in predictor.propagate_in_video(
        state, start_frame_idx=start_local, reverse=reverse
    ):
        frame_idx = chunk_start + int(local_idx)
        frame_bgr = cv2.imread(str(frames_dir / f"{frame_idx:06d}.jpg"), cv2.IMREAD_COLOR)
        for i, obj_id in enumerate(obj_ids):
            track = tracks.get(int(obj_id))
            if track is None or not track.alive:
                continue
            mask = logits_to_mask(mask_logits[i])
            update_track_with_mask(track, frame_idx, mask, frame_bgr, clf, args, keep_args)


def track_video(
    video_name: str,
    predictor,
    clf: GalleryClassifier,
    args: argparse.Namespace,
    keep_args: argparse.Namespace,
) -> dict:
    frames_dir = args.frames_dir / video_name
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames in {frames_dir}")
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    frame_hw = first.shape[:2]
    kept_path = args.candidates_dir / video_name / "kept.json"
    kept = json.loads(kept_path.read_text())
    kept_by_frame: dict[int, list[dict]] = defaultdict(list)
    for cand in kept:
        kept_by_frame[int(cand["frame_index"])].append(cand)

    tracks: dict[int, Track] = {}
    next_id = 1
    chunk_root = args.out_dir / video_name / "_chunks"
    chunk_root.mkdir(parents=True, exist_ok=True)

    ranges = chunk_ranges(len(frame_paths), args.chunk_size, args.overlap)
    print(f"{video_name}: frames={len(frame_paths)} kept={len(kept)} chunks={len(ranges)}", flush=True)

    for chunk_i, (start, end) in enumerate(ranges):
        chunk_dir = chunk_root / f"{start:06d}_{end:06d}"
        prepare_chunk_dir(frames_dir, start, end, chunk_dir)
        state = predictor.init_state(str(chunk_dir), offload_video_to_cpu=True, offload_state_to_cpu=True)

        # Carry live tracks into the overlap using the last mask inside this chunk.
        for track in tracks.values():
            if not track.alive:
                continue
            seed_frames = [f for f in track.frames if start <= f < end]
            if not seed_frames:
                continue
            seed_frame = min(seed_frames)
            local_idx = seed_frame - start
            predictor.add_new_mask(state, local_idx, track.track_id, track.frames[seed_frame]["mask"])
            track.unlike_run = 0

        # Walk candidate frames in this chunk and open or merge tracks.
        cand_frames = sorted(f for f in kept_by_frame if start <= f < end)
        last_local = -1
        for frame_idx in cand_frames:
            local_idx = frame_idx - start
            if state["obj_ids"] and local_idx > last_local:
                propagate_and_record(
                    predictor,
                    state,
                    tracks,
                    0 if last_local < 0 else last_local,
                    False,
                    start,
                    frames_dir,
                    clf,
                    args,
                    keep_args,
                    video_name,
                )
            frame_bgr = cv2.imread(str(frames_dir / f"{frame_idx:06d}.jpg"), cv2.IMREAD_COLOR)
            for cand in kept_by_frame[frame_idx]:
                mask = candidate_mask(cand, args.candidates_dir, frame_hw)
                match_id = best_match(mask, tracks, frame_idx, args.iou_merge)
                if match_id is not None:
                    tracks[match_id].score = max(tracks[match_id].score, float(cand.get("max_sim", 0.0)))
                    continue
                track = Track(next_id, str(cand.get("pred", "plastic")), float(cand.get("max_sim", 0.0)))
                track.seed_frame = frame_idx
                tracks[next_id] = track
                predictor.add_new_mask(state, local_idx, next_id, mask)
                bbox = mask_to_bbox(mask)
                if bbox is not None:
                    track.add_obs(frame_idx, mask, bbox, int(mask.sum()))
                next_id += 1
            last_local = local_idx

        if state["obj_ids"]:
            start_local = 0 if last_local < 0 else last_local
            propagate_and_record(
                predictor,
                state,
                tracks,
                start_local,
                False,
                start,
                frames_dir,
                clf,
                args,
                keep_args,
                video_name,
            )
            # Reverse from the earliest seeded object to fill frames before first detection.
            seed_locals = []
            for track in tracks.values():
                if track.seed_frame is not None and start <= track.seed_frame < end:
                    seed_locals.append(track.seed_frame - start)
            if seed_locals:
                reverse_start = min(seed_locals)
                if reverse_start > 0:
                    propagate_and_record(
                        predictor,
                        state,
                        tracks,
                        reverse_start,
                        True,
                        start,
                        frames_dir,
                        clf,
                        args,
                        keep_args,
                        video_name,
                    )

        print(
            f"  {video_name} chunk {chunk_i + 1}/{len(ranges)} frames={start}-{end - 1} tracks={sum(1 for t in tracks.values() if t.frames)}",
            flush=True,
        )
        next_start = ranges[chunk_i + 1][0] if chunk_i + 1 < len(ranges) else end
        for track in tracks.values():
            for frame_idx, obs in track.frames.items():
                if frame_idx < next_start:
                    obs.pop("mask", None)
        del state
        torch.cuda.empty_cache()

    serializable = []
    boxes = []
    for track in tracks.values():
        if not track.frames:
            continue
        frame_items = []
        for frame_idx in sorted(track.frames):
            obs = track.frames[frame_idx]
            item = {
                "frame_index": frame_idx,
                "bbox": obs["bbox"],
                "area": obs["area"],
            }
            frame_items.append(item)
            boxes.append(
                {
                    "video": video_name,
                    "track_id": track.track_id,
                    "frame_index": frame_idx,
                    "class": track.pred,
                    "bbox": obs["bbox"],
                    "score": track.score,
                    "area": obs["area"],
                }
            )
        serializable.append(
            {
                "track_id": track.track_id,
                "class": track.pred,
                "score": track.score,
                "num_frames": len(frame_items),
                "frames": frame_items,
            }
        )

    out_video = args.out_dir / video_name
    out_video.mkdir(parents=True, exist_ok=True)
    (out_video / "tracks.json").write_text(json.dumps(serializable, indent=2) + "\n")
    (out_video / "boxes.json").write_text(json.dumps(boxes, indent=2) + "\n")
    summary = {
        "video": video_name,
        "frames": len(frame_paths),
        "kept_candidates": len(kept),
        "tracks": len(serializable),
        "boxes": len(boxes),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "iou_merge": args.iou_merge,
        "unlike_patience": args.unlike_patience,
    }
    (out_video / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    shutil.rmtree(chunk_root, ignore_errors=True)
    return summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    keep_args = argparse.Namespace(
        min_vote=4,
        min_class_sim=0.62,
        min_margin=0.08,
        metal_min_sim=0.64,
        metal_min_margin=0.10,
        plastic_min_sim=0.62,
    )

    # SAM2 stores mask memory as bfloat16. Official inference turns on CUDA
    # autocast so those features match the float32 attention weights.
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with amp_ctx:
        print("loading SAM2 video predictor", flush=True)
        predictor = build_sam2_video_predictor(args.sam_config, str(args.sam_ckpt), device=str(device))
        print("loading DINOv2 gallery", flush=True)
        clf = GalleryClassifier(args.gallery, args.dino_model, args.image_size, device)

        summaries = []
        for video_name in args.videos:
            summaries.append(track_video(video_name, predictor, clf, args, keep_args))
        (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
