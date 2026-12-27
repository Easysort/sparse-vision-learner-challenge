#!/usr/bin/env python3
"""Extract frames, run SAM2 AMG, filter masks, classify with the DINOv2 gallery."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2


ROOT = Path(__file__).resolve().parent
DEFAULT_GALLERY = ROOT / "gallery" / "dinov2_giant.npz"
DEFAULT_DINO = ROOT / "models" / "dinov2-giant"
DEFAULT_SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_SAM_CKPT = ROOT / "models" / "sam2.1-hiera-large" / "sam2.1_hiera_large.pt"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate metal/plastic candidate masks.")
    ap.add_argument("--videos", nargs="+", default=["belt_01", "belt_02", "belt_03", "belt_04"])
    ap.add_argument("--max-frames", type=int, default=0, help="If >0, only use the first N frames of each video.")
    ap.add_argument("--frame-stride", type=int, default=4, help="Run SAM2 every N frames.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "candidates")
    ap.add_argument("--frames-dir", type=Path, default=ROOT / "frames")
    ap.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY)
    ap.add_argument("--dino-model", type=Path, default=DEFAULT_DINO)
    ap.add_argument("--sam-config", default=DEFAULT_SAM_CFG)
    ap.add_argument("--sam-ckpt", type=Path, default=DEFAULT_SAM_CKPT)
    ap.add_argument("--pad-ratio", type=float, default=0.40)
    ap.add_argument("--image-size", type=int, default=518)
    ap.add_argument("--min-area", type=int, default=160)
    ap.add_argument("--max-area", type=int, default=28000)
    ap.add_argument("--max-side", type=int, default=360)
    ap.add_argument("--edge-margin", type=int, default=4)
    ap.add_argument("--min-vote", type=int, default=4)
    ap.add_argument("--min-class-sim", type=float, default=0.62)
    ap.add_argument("--min-margin", type=float, default=0.08)
    ap.add_argument("--metal-min-sim", type=float, default=0.64)
    ap.add_argument("--metal-min-margin", type=float, default=0.10)
    ap.add_argument("--plastic-min-sim", type=float, default=0.62)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--points-per-side", type=int, default=48)
    ap.add_argument("--pred-iou-thresh", type=float, default=0.62)
    ap.add_argument("--stability-score-thresh", type=float, default=0.86)
    ap.add_argument("--reclass-only", action="store_true", help="Reuse existing crops and rerun DINOv2 + keep rules.")
    return ap.parse_args()


def extract_frames(video_path: Path, frames_dir: Path, max_frames: int) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    paths: list[Path] = []
    idx = 0
    while True:
        if max_frames > 0 and idx >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break
        out = frames_dir / f"{idx:06d}.jpg"
        if not out.exists():
            cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        paths.append(out)
        idx += 1
    cap.release()
    return paths


def mask_is_reasonable(mask: dict, image_hw: tuple[int, int], args: argparse.Namespace) -> tuple[bool, str]:
    h, w = image_hw
    x, y, bw, bh = [float(v) for v in mask["bbox"]]
    area = int(mask["area"])
    if area < args.min_area:
        return False, "too_small"
    if area > args.max_area or bw > args.max_side or bh > args.max_side:
        return False, "too_large"
    m = args.edge_margin
    if x <= m or y <= m or (x + bw) >= (w - m) or (y + bh) >= (h - m):
        return False, "touch_border"
    # Rail bands: top/bottom dark edges of the conveyor.
    cy = y + bh / 2.0
    if cy < 0.08 * h or cy > 0.92 * h:
        return False, "rail_band"
    return True, "ok"


FILL_BGR = (128, 128, 128)
MASK_DIFF_THRESH = 8


def recover_mask(crop_bgr: np.ndarray) -> np.ndarray:
    diff = np.abs(crop_bgr.astype(np.int16) - FILL_BGR[0]).max(axis=2)
    return (diff > MASK_DIFF_THRESH).astype(np.uint8)


def appearance_features(crop_bgr: np.ndarray) -> dict:
    mask = recover_mask(crop_bgr)
    empty = {
        "circ": 0.0,
        "solidity": 0.0,
        "aspect": 1.0,
        "V": 0.0,
        "S": 0.0,
        "bright": 0.0,
        "std": 0.0,
        "contrast": 0.0,
        "mask_area": 0,
    }
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return empty
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < 1.0:
        return empty
    peri = float(cv2.arcLength(contour, True))
    circ = float(4.0 * np.pi * area / (peri * peri + 1e-6))
    hull = cv2.convexHull(contour)
    solidity = float(area / (cv2.contourArea(hull) + 1e-6))
    _, _, bw, bh = cv2.boundingRect(contour)
    aspect = float(max(bw, bh) / max(1, min(bw, bh)))
    selected = mask > 0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2][selected]
    sat = hsv[:, :, 1][selected]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    bright = float(((value >= 180) & (sat <= 35)).mean()) if value.size else 0.0
    contrast = float(np.abs(gray.astype(np.float32) - blur.astype(np.float32))[selected].mean()) if selected.any() else 0.0
    return {
        "circ": circ,
        "solidity": solidity,
        "aspect": aspect,
        "V": float(value.mean()) if value.size else 0.0,
        "S": float(sat.mean()) if sat.size else 0.0,
        "bright": bright,
        "std": float(gray[selected].std()) if selected.any() else 0.0,
        "contrast": contrast,
        "mask_area": int(selected.sum()),
    }


def decide_keep(decision: dict, feats: dict, args: argparse.Namespace) -> dict:
    vote_ok = decision["vote"] >= args.min_vote and decision["margin"] >= args.min_margin
    metal_shape = feats["circ"] <= 0.28 or feats["solidity"] <= 0.60 or feats["aspect"] >= 2.5
    brown = feats["S"] >= 30.0 and feats["V"] < 150.0
    white = feats["V"] >= 170.0 and feats["S"] <= 30.0 and feats["bright"] >= 0.40
    crumpled = feats["std"] >= 42.0 and feats["V"] >= 170.0 and feats["S"] <= 30.0 and feats["bright"] >= 0.35
    pale_stone = feats["circ"] >= 0.80 and feats["contrast"] < 10.2
    smooth_pale = feats["contrast"] < 9.5 and feats["V"] < 220.0

    keep = False
    reason = "low_confidence"
    if decision["max_sim"] < float(decision.get("reject_threshold", 0.0)):
        reason = "unlike_both"
    elif decision["margin"] < args.min_margin:
        reason = "classes_close"
    elif not vote_ok:
        reason = "low_confidence"
    elif decision["pred"] == "metal":
        if (
            decision["max_sim"] >= args.metal_min_sim
            and decision["margin"] >= args.metal_min_margin
            and metal_shape
            and not brown
        ):
            keep = True
            reason = "keep"
        elif brown:
            reason = "brown_stone"
        elif not metal_shape:
            reason = "metal_shape"
        else:
            reason = "low_confidence"
    elif decision["pred"] == "plastic":
        if pale_stone or smooth_pale:
            reason = "pale_stone"
        elif not (white or crumpled):
            reason = "not_white_plastic"
        elif decision["max_sim"] < args.plastic_min_sim:
            reason = "low_confidence"
        else:
            keep = True
            reason = "keep"
    else:
        reason = "unlike_both"

    out = dict(decision)
    out.update({f"app_{k}": v for k, v in feats.items()})
    out["keep"] = bool(keep)
    out["reason"] = reason
    return out


def crop_with_context(image_bgr: np.ndarray, bbox_xywh: list[float], pad_ratio: float) -> tuple[np.ndarray, list[int]]:
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in bbox_xywh]
    pad_x = pad_ratio * bw
    pad_y = pad_ratio * bh
    x1 = max(0, int(np.floor(x - pad_x)))
    y1 = max(0, int(np.floor(y - pad_y)))
    x2 = min(w, int(np.ceil(x + bw + pad_x)))
    y2 = min(h, int(np.ceil(y + bh + pad_y)))
    return image_bgr[y1:y2, x1:x2].copy(), [x1, y1, x2 - x1, y2 - y1]


def apply_mask_fill(crop_bgr: np.ndarray, full_mask: np.ndarray, crop_xywh: list[int]) -> np.ndarray:
    x, y, w, h = crop_xywh
    mask_crop = full_mask[y : y + h, x : x + w].astype(bool)
    out = np.full_like(crop_bgr, FILL_BGR)
    out[mask_crop] = crop_bgr[mask_crop]
    return out


def nms_masks(cands: list[dict], iou_thresh: float = 0.5) -> list[dict]:
    if not cands:
        return []
    boxes = []
    scores = []
    for c in cands:
        x, y, w, h = c["bbox"]
        boxes.append([x, y, x + w, y + h])
        scores.append(float(c.get("predicted_iou", 0.0)))
    boxes_t = torch.tensor(boxes, dtype=torch.float32)
    scores_t = torch.tensor(scores, dtype=torch.float32)
    from torchvision.ops import nms

    keep = nms(boxes_t, scores_t, iou_thresh).cpu().numpy().tolist()
    return [cands[i] for i in keep]


class GalleryClassifier:
    def __init__(self, gallery_path: Path, model_dir: Path, image_size: int, device: torch.device):
        data = np.load(gallery_path)
        self.features = data["features"].astype(np.float32)
        self.labels = data["labels"].astype(str)
        self.k = int(data["k"])
        self.reject_threshold = float(data["reject_threshold"])
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.processor.size = {"shortest_edge": image_size}
        self.processor.crop_size = {"height": image_size, "width": image_size}
        self.model = AutoModel.from_pretrained(model_dir).eval().to(device)
        self.device = device

    @torch.inference_mode()
    def encode(self, crops_rgb: list[Image.Image], batch_size: int = 8) -> np.ndarray:
        feats = []
        for start in range(0, len(crops_rgb), batch_size):
            batch = crops_rgb[start : start + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            cls = self.model(**inputs).last_hidden_state[:, 0]
            cls = torch.nn.functional.normalize(cls.float(), dim=-1)
            feats.append(cls.cpu().numpy())
        if not feats:
            return np.zeros((0, self.features.shape[1]), dtype=np.float32)
        return np.concatenate(feats, axis=0).astype(np.float32)

    def classify(self, feat: np.ndarray, min_vote: int, min_class_sim: float, min_margin: float) -> dict:
        sim = self.features @ feat
        metal_sim = float(sim[self.labels == "metal"].max())
        plastic_sim = float(sim[self.labels == "plastic"].max())
        max_sim = max(metal_sim, plastic_sim)
        nn_idx = np.argpartition(-sim, kth=self.k - 1)[: self.k]
        votes = Counter(self.labels[i] for i in nn_idx)
        pred, vote = votes.most_common(1)[0]
        class_sim = metal_sim if pred == "metal" else plastic_sim
        other_sim = plastic_sim if pred == "metal" else metal_sim
        margin = class_sim - other_sim
        return {
            "pred": pred,
            "vote": int(vote),
            "metal_sim": metal_sim,
            "plastic_sim": plastic_sim,
            "class_sim": class_sim,
            "max_sim": max_sim,
            "margin": margin,
            "reject_threshold": self.reject_threshold,
        }


def make_contact_sheet(image_paths: list[Path], out_path: Path, labels: list[str], cols: int = 8, thumb: int = 128) -> None:
    if not image_paths:
        blank = np.full((thumb, thumb, 3), 40, dtype=np.uint8)
        cv2.imwrite(str(out_path), blank)
        return
    rows = (len(image_paths) + cols - 1) // cols
    sheet = np.full((rows * (thumb + 22), cols * thumb, 3), 30, dtype=np.uint8)
    for i, (path, label) in enumerate(zip(image_paths, labels)):
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        scale = thumb / max(h, w)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        y0 = r * (thumb + 22)
        x0 = c * thumb
        sheet[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(sheet, label[:18], (x0 + 2, y0 + thumb + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), sheet)


def process_video(video_name: str, args: argparse.Namespace, generator: SAM2AutomaticMaskGenerator, clf: GalleryClassifier) -> dict:
    video_path = ROOT / "data" / "unlabeled" / f"{video_name}.mp4"
    frames_dir = args.frames_dir / video_name
    frame_paths = extract_frames(video_path, frames_dir, args.max_frames)
    video_out = args.out_dir / video_name
    crop_dir = video_out / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    kept_records: list[dict] = []
    filter_counts: Counter = Counter()
    class_counts: Counter = Counter()

    sam_indices = list(range(0, len(frame_paths), args.frame_stride))
    print(f"{video_name}: frames={len(frame_paths)} sam_frames={len(sam_indices)}", flush=True)

    pending_crops: list[Image.Image] = []
    pending_meta: list[dict] = []

    def flush_pending() -> None:
        nonlocal pending_crops, pending_meta
        if not pending_crops:
            return
        feats = clf.encode(pending_crops)
        for meta, feat, crop in zip(pending_meta, feats, pending_crops):
            crop_bgr = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
            decision = decide_keep(
                clf.classify(feat, args.min_vote, args.min_class_sim, args.min_margin),
                appearance_features(crop_bgr),
                args,
            )
            rec = {**meta, **decision}
            all_records.append(rec)
            class_counts[decision["reason"]] += 1
            if decision["keep"]:
                kept_records.append(rec)
        pending_crops = []
        pending_meta = []

    for fi, frame_idx in enumerate(sam_indices):
        frame_bgr = cv2.imread(str(frame_paths[frame_idx]), cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        masks = generator.generate(frame_rgb)
        raw_n = len(masks)
        filtered = []
        for mi, mask in enumerate(masks):
            ok, reason = mask_is_reasonable(mask, frame_bgr.shape[:2], args)
            if not ok:
                filter_counts[reason] += 1
                continue
            filtered.append(mask)
        filtered = nms_masks(filtered, 0.5)
        filter_counts["kept_after_geom"] += len(filtered)
        filter_counts["raw_masks"] += raw_n

        for mi, mask in enumerate(filtered):
            crop_bgr, crop_box = crop_with_context(frame_bgr, mask["bbox"], args.pad_ratio)
            crop_bgr = apply_mask_fill(crop_bgr, mask["segmentation"], crop_box)
            crop_name = f"f{frame_idx:06d}_m{mi:03d}.jpg"
            crop_path = crop_dir / crop_name
            cv2.imwrite(str(crop_path), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            pending_crops.append(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
            pending_meta.append(
                {
                    "video": video_name,
                    "frame_index": frame_idx,
                    "mask_index": mi,
                    "bbox": [float(v) for v in mask["bbox"]],
                    "area": int(mask["area"]),
                    "predicted_iou": float(mask["predicted_iou"]),
                    "stability_score": float(mask.get("stability_score", 0.0)),
                    "crop_xywh": crop_box,
                    "crop_path": str(crop_path.relative_to(args.out_dir)),
                }
            )
            if len(pending_crops) >= 16:
                flush_pending()
        print(f"  {video_name} sam {fi + 1}/{len(sam_indices)} frame={frame_idx} raw={raw_n} geom={len(filtered)}", flush=True)

    flush_pending()

    kept_paths = [args.out_dir / r["crop_path"] for r in kept_records]
    kept_labels = [f"{r['pred'][:1]} {r['frame_index']} {r['max_sim']:.2f}" for r in kept_records]
    make_contact_sheet(kept_paths, video_out / "kept_contact.jpg", kept_labels)

    summary = {
        "video": video_name,
        "frames": len(frame_paths),
        "sam_frames": len(sam_indices),
        "raw_masks": int(filter_counts["raw_masks"]),
        "geom_kept": int(filter_counts["kept_after_geom"]),
        "classified": len(all_records),
        "kept": len(kept_records),
        "kept_metal": sum(1 for r in kept_records if r["pred"] == "metal"),
        "kept_plastic": sum(1 for r in kept_records if r["pred"] == "plastic"),
        "filter_counts": dict(filter_counts),
        "decision_counts": dict(class_counts),
        "thresholds": {
            "reject_threshold": clf.reject_threshold,
            "min_vote": args.min_vote,
            "min_class_sim": args.min_class_sim,
            "min_margin": args.min_margin,
            "metal_min_sim": args.metal_min_sim,
            "metal_min_margin": args.metal_min_margin,
            "plastic_min_sim": args.plastic_min_sim,
            "white_v": 170.0,
            "white_s": 30.0,
            "white_bright": 0.40,
            "crumpled_std": 42.0,
            "crumpled_bright": 0.35,
            "min_area": args.min_area,
            "max_area": args.max_area,
            "points_per_side": args.points_per_side,
            "pred_iou_thresh": args.pred_iou_thresh,
            "stability_score_thresh": args.stability_score_thresh,
        },
    }
    (video_out / "all_candidates.json").write_text(json.dumps(all_records, indent=2) + "\n")
    (video_out / "kept.json").write_text(json.dumps(kept_records, indent=2) + "\n")
    (video_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def reclass_video(video_name: str, args: argparse.Namespace, clf: GalleryClassifier) -> dict:
    video_out = args.out_dir / video_name
    cand_path = video_out / "all_candidates.json"
    if not cand_path.exists():
        raise FileNotFoundError(f"Missing {cand_path}; run SAM first or point --out-dir at existing candidates.")
    old_records = json.loads(cand_path.read_text())
    all_records: list[dict] = []
    kept_records: list[dict] = []
    class_counts: Counter = Counter()

    pending_crops: list[Image.Image] = []
    pending_meta: list[dict] = []
    pending_bgr: list[np.ndarray] = []

    def flush_pending() -> None:
        nonlocal pending_crops, pending_meta, pending_bgr
        if not pending_crops:
            return
        feats = clf.encode(pending_crops)
        for meta, feat, crop_bgr in zip(pending_meta, feats, pending_bgr):
            decision = decide_keep(
                clf.classify(feat, args.min_vote, args.min_class_sim, args.min_margin),
                appearance_features(crop_bgr),
                args,
            )
            rec = {**meta, **decision}
            all_records.append(rec)
            class_counts[decision["reason"]] += 1
            if decision["keep"]:
                kept_records.append(rec)
        pending_crops = []
        pending_meta = []
        pending_bgr = []

    print(f"{video_name}: reclass {len(old_records)} crops", flush=True)
    for rec in old_records:
        crop_path = args.out_dir / rec["crop_path"]
        crop_bgr = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        if crop_bgr is None:
            raise FileNotFoundError(crop_path)
        meta = {
            k: rec[k]
            for k in (
                "video",
                "frame_index",
                "mask_index",
                "bbox",
                "area",
                "predicted_iou",
                "stability_score",
                "crop_xywh",
                "crop_path",
            )
            if k in rec
        }
        pending_crops.append(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))
        pending_bgr.append(crop_bgr)
        pending_meta.append(meta)
        if len(pending_crops) >= 16:
            flush_pending()
    flush_pending()

    kept_paths = [args.out_dir / r["crop_path"] for r in kept_records]
    kept_labels = [f"{r['pred'][:1]} {r['frame_index']} {r['max_sim']:.2f}" for r in kept_records]
    make_contact_sheet(kept_paths, video_out / "kept_contact.jpg", kept_labels)
    summary = {
        "video": video_name,
        "classified": len(all_records),
        "kept": len(kept_records),
        "kept_metal": sum(1 for r in kept_records if r["pred"] == "metal"),
        "kept_plastic": sum(1 for r in kept_records if r["pred"] == "plastic"),
        "decision_counts": dict(class_counts),
        "reclass_only": True,
        "thresholds": {
            "reject_threshold": clf.reject_threshold,
            "min_vote": args.min_vote,
            "min_margin": args.min_margin,
            "metal_min_sim": args.metal_min_sim,
            "metal_min_margin": args.metal_min_margin,
            "plastic_min_sim": args.plastic_min_sim,
            "white_v": 170.0,
            "white_s": 30.0,
            "white_bright": 0.40,
            "crumpled_std": 42.0,
            "crumpled_bright": 0.35,
        },
    }
    (video_out / "all_candidates.json").write_text(json.dumps(all_records, indent=2) + "\n")
    (video_out / "kept.json").write_text(json.dumps(kept_records, indent=2) + "\n")
    (video_out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("loading DINOv2 gallery", flush=True)
    clf = GalleryClassifier(args.gallery, args.dino_model, args.image_size, device)

    summaries = []
    if args.reclass_only:
        for video_name in args.videos:
            summaries.append(reclass_video(video_name, args, clf))
        (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        return

    print("loading SAM2", flush=True)
    sam = build_sam2(args.sam_config, str(args.sam_ckpt), device=str(device))
    generator = SAM2AutomaticMaskGenerator(
        sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        min_mask_region_area=100,
    )

    for video_name in args.videos:
        summaries.append(process_video(video_name, args, generator, clf))
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
