#!/usr/bin/env python3
"""Build a DINOv2 giant gallery from the 200 labeled example crops.

Crops each object with surrounding context, extracts L2-normalized CLS
features, then estimates a kNN reject threshold by leave-one-out.
"""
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

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


ROOT = Path(__file__).resolve().parent
DEFAULT_ANN = ROOT / "data" / "examples" / "annotations.json"
DEFAULT_MODEL = ROOT / "models" / "dinov2-giant"
DEFAULT_OUT = ROOT / "gallery" / "dinov2_giant.npz"
DEFAULT_REPORT = ROOT / "gallery" / "dinov2_giant_threshold_report.json"
DEFAULT_SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_SAM_CKPT = ROOT / "models" / "sam2.1-hiera-large" / "sam2.1_hiera_large.pt"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build DINOv2 giant example gallery.")
    ap.add_argument("--annotations", type=Path, default=DEFAULT_ANN)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--pad-ratio", type=float, default=0.40, help="Context padding as a fraction of bbox width/height.")
    ap.add_argument("--image-size", type=int, default=518, help="DINOv2 input size. Giant was trained at 518.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--keep-percentile", type=float, default=5.0, help="LOO max-sim percentile used as reject threshold.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sam-config", default=DEFAULT_SAM_CFG)
    ap.add_argument("--sam-ckpt", type=Path, default=DEFAULT_SAM_CKPT)
    ap.add_argument("--debug-dir", type=Path, default=ROOT / "gallery" / "masked_examples")
    return ap.parse_args()


def load_examples(ann_path: Path) -> list[dict]:
    payload = json.loads(ann_path.read_text())
    examples = payload["examples"]
    if len(examples) != 200:
        raise RuntimeError(f"Expected 200 examples, got {len(examples)}")
    return examples


FILL_BGR = (128, 128, 128)


def crop_with_context(image_bgr: np.ndarray, bbox: list[float], pad_ratio: float) -> tuple[np.ndarray, list[int]]:
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in bbox]
    pad_x = pad_ratio * bw
    pad_y = pad_ratio * bh
    x1 = max(0, int(np.floor(x - pad_x)))
    y1 = max(0, int(np.floor(y - pad_y)))
    x2 = min(w, int(np.ceil(x + bw + pad_x)))
    y2 = min(h, int(np.ceil(y + bh + pad_y)))
    if x2 <= x1 or y2 <= y1:
        raise RuntimeError(f"Empty crop for bbox={bbox} image={w}x{h}")
    return image_bgr[y1:y2, x1:x2].copy(), [x1, y1, x2 - x1, y2 - y1]


def mask_outside_bbox(crop_bgr: np.ndarray, crop_xywh: list[int], bbox: list[float]) -> np.ndarray:
    """Keep the labeled box and fill surrounding belt with gray so DINOv2 sees the object."""
    x1, y1, _, _ = crop_xywh
    bx, by, bw, bh = [float(v) for v in bbox]
    out = np.full_like(crop_bgr, FILL_BGR)
    ix1 = max(0, int(np.floor(bx)) - x1)
    iy1 = max(0, int(np.floor(by)) - y1)
    ix2 = min(crop_bgr.shape[1], int(np.ceil(bx + bw)) - x1)
    iy2 = min(crop_bgr.shape[0], int(np.ceil(by + bh)) - y1)
    if ix2 > ix1 and iy2 > iy1:
        out[iy1:iy2, ix1:ix2] = crop_bgr[iy1:iy2, ix1:ix2]
    return out


def polygon_mask(image_hw: tuple[int, int], polygon: list) -> np.ndarray | None:
    if not polygon:
        return None
    mask = np.zeros(image_hw, dtype=np.uint8)
    pts = np.asarray(polygon, dtype=np.int32)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return None
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def box_iou_mask(mask: np.ndarray, bbox: list[float]) -> float:
    h, w = mask.shape[:2]
    x, y, bw, bh = [float(v) for v in bbox]
    x1 = max(0, int(np.floor(x)))
    y1 = max(0, int(np.floor(y)))
    x2 = min(w, int(np.ceil(x + bw)))
    y2 = min(h, int(np.ceil(y + bh)))
    box = np.zeros((h, w), dtype=bool)
    if x2 > x1 and y2 > y1:
        box[y1:y2, x1:x2] = True
    inter = np.logical_and(mask, box).sum()
    union = np.logical_or(mask, box).sum()
    return float(inter / union) if union else 0.0


def sam_mask_from_box(predictor: SAM2ImagePredictor, image_bgr: np.ndarray, bbox: list[float]) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)
    x, y, bw, bh = [float(v) for v in bbox]
    box = np.array([x, y, x + bw, y + bh], dtype=np.float32)
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    best_idx = 0
    best_key = (-1.0, -1.0)
    for i, mask in enumerate(masks):
        mask_bool = mask.astype(bool)
        iou = box_iou_mask(mask_bool, bbox)
        key = (iou, float(scores[i]))
        if key > best_key:
            best_key = key
            best_idx = i
    chosen = masks[best_idx].astype(bool)
    if chosen.sum() < 20 or best_key[0] < 0.15:
        fallback = np.zeros(image_bgr.shape[:2], dtype=bool)
        h, w = fallback.shape
        x1 = max(0, int(np.floor(x)))
        y1 = max(0, int(np.floor(y)))
        x2 = min(w, int(np.ceil(x + bw)))
        y2 = min(h, int(np.ceil(y + bh)))
        fallback[y1:y2, x1:x2] = True
        return fallback
    return chosen


def apply_mask_fill(crop_bgr: np.ndarray, full_mask: np.ndarray, crop_xywh: list[int]) -> np.ndarray:
    x, y, w, h = crop_xywh
    mask_crop = full_mask[y : y + h, x : x + w].astype(bool)
    out = np.full_like(crop_bgr, FILL_BGR)
    out[mask_crop] = crop_bgr[mask_crop]
    return out


def load_crops(
    examples: list[dict],
    examples_root: Path,
    pad_ratio: float,
    predictor: SAM2ImagePredictor,
    debug_dir: Path | None,
) -> tuple[list[Image.Image], list[list[int]]]:
    crops: list[Image.Image] = []
    crop_boxes: list[list[int]] = []
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
    for i, ex in enumerate(examples):
        path = examples_root / ex["file"]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read {path}")
        poly = polygon_mask(image.shape[:2], ex.get("polygon_in_crop") or [])
        full_mask = poly if poly is not None else sam_mask_from_box(predictor, image, ex["bbox_in_crop"])
        crop_bgr, crop_box = crop_with_context(image, ex["bbox_in_crop"], pad_ratio)
        crop_bgr = apply_mask_fill(crop_bgr, full_mask, crop_box)
        if debug_dir is not None:
            cv2.imwrite(str(debug_dir / f"{ex['id']}.jpg"), crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crops.append(Image.fromarray(crop_rgb))
        crop_boxes.append(crop_box)
        if (i + 1) % 20 == 0:
            print(f"masked examples {i + 1}/{len(examples)}", flush=True)
    return crops, crop_boxes


@torch.inference_mode()
def extract_features(
    crops: list[Image.Image],
    model_dir: Path,
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    processor = AutoImageProcessor.from_pretrained(model_dir)
    processor.size = {"shortest_edge": image_size}
    processor.crop_size = {"height": image_size, "width": image_size}
    model = AutoModel.from_pretrained(model_dir)
    model.eval()
    model.to(device)

    feats: list[np.ndarray] = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start : start + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = model(**inputs)
        cls = outputs.last_hidden_state[:, 0]
        cls = torch.nn.functional.normalize(cls.float(), dim=-1)
        feats.append(cls.cpu().numpy())
        print(f"features {min(start + batch_size, len(crops))}/{len(crops)}", flush=True)
    return np.concatenate(feats, axis=0).astype(np.float32)


def knn_predict(sim_row: np.ndarray, labels: np.ndarray, k: int) -> tuple[str, float, dict[str, float]]:
    nn_idx = np.argpartition(-sim_row, kth=k - 1)[:k]
    nn_idx = nn_idx[np.argsort(-sim_row[nn_idx])]
    votes = Counter(labels[i] for i in nn_idx)
    class_scores = {
        "metal": float(sim_row[labels == "metal"].max()) if np.any(labels == "metal") else -1.0,
        "plastic": float(sim_row[labels == "plastic"].max()) if np.any(labels == "plastic") else -1.0,
    }
    top_label, top_count = votes.most_common(1)[0]
    tied = [lab for lab, c in votes.items() if c == top_count]
    if len(tied) > 1:
        mean_sim = {
            lab: float(np.mean([sim_row[i] for i in nn_idx if labels[i] == lab]))
            for lab in tied
        }
        top_label = max(tied, key=lambda lab: mean_sim[lab])
    return top_label, float(sim_row[nn_idx[0]]), class_scores


def leave_one_out(features: np.ndarray, labels: np.ndarray, ids: list[str], k: int, keep_percentile: float) -> dict:
    sim = features @ features.T
    np.fill_diagonal(sim, -np.inf)
    n = len(labels)
    records = []
    correct = 0
    confusion = {"metal": {"metal": 0, "plastic": 0}, "plastic": {"metal": 0, "plastic": 0}}
    max_sims = []
    same_sims = []
    other_sims = []

    for i in range(n):
        pred, nn_sim, class_scores = knn_predict(sim[i], labels, k)
        true = str(labels[i])
        ok = pred == true
        correct += int(ok)
        confusion[true][pred] += 1
        max_sim = float(sim[i].max())
        same_sim = class_scores[true]
        other = "plastic" if true == "metal" else "metal"
        other_sim = class_scores[other]
        max_sims.append(max_sim)
        same_sims.append(same_sim)
        other_sims.append(other_sim)
        records.append(
            {
                "id": ids[i],
                "true": true,
                "pred": pred,
                "correct": ok,
                "nn_sim": nn_sim,
                "max_sim": max_sim,
                "metal_sim": class_scores["metal"],
                "plastic_sim": class_scores["plastic"],
                "margin": same_sim - other_sim,
            }
        )

    max_sims_arr = np.asarray(max_sims, dtype=np.float32)
    same_arr = np.asarray(same_sims, dtype=np.float32)
    other_arr = np.asarray(other_sims, dtype=np.float32)
    threshold = float(np.percentile(max_sims_arr, keep_percentile))
    rejected = [r for r in records if r["max_sim"] < threshold]
    kept = [r for r in records if r["max_sim"] >= threshold]
    kept_correct = sum(int(r["correct"]) for r in kept)

    def stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "min": float(arr.min()),
            "p5": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
        }

    per_class = {}
    for cls in ("metal", "plastic"):
        cls_recs = [r for r in records if r["true"] == cls]
        per_class[cls] = {
            "n": len(cls_recs),
            "accuracy": float(sum(int(r["correct"]) for r in cls_recs) / len(cls_recs)),
            "max_sim": stats(np.asarray([r["max_sim"] for r in cls_recs], dtype=np.float32)),
            "margin": stats(np.asarray([r["margin"] for r in cls_recs], dtype=np.float32)),
        }

    mistakes = [r for r in records if not r["correct"]]
    return {
        "k": k,
        "metric": "cosine",
        "n": n,
        "accuracy": correct / n,
        "confusion": confusion,
        "keep_percentile": keep_percentile,
        "reject_threshold": threshold,
        "reject_rule": "discard if max cosine to metal gallery and plastic gallery are both < reject_threshold",
        "loo_rejected": len(rejected),
        "loo_kept": len(kept),
        "loo_kept_accuracy": (kept_correct / len(kept)) if kept else 0.0,
        "max_sim": stats(max_sims_arr),
        "same_class_sim": stats(same_arr),
        "other_class_sim": stats(other_arr),
        "margin": stats(same_arr - other_arr),
        "per_class": per_class,
        "mistakes": mistakes,
        "rejected_examples": rejected,
        "records": records,
    }


def write_markdown_report(report: dict, path: Path) -> None:
    lines = [
        "# DINOv2 giant gallery threshold report",
        "",
        f"- examples: {report['n']}",
        f"- kNN: k={report['k']}, metric={report['metric']}",
        f"- leave-one-out accuracy: {report['accuracy']:.4f}",
        f"- reject threshold: {report['reject_threshold']:.6f}  (LOO max-sim p{report['keep_percentile']:g})",
        f"- reject rule: {report['reject_rule']}",
        f"- LOO kept / rejected: {report['loo_kept']} / {report['loo_rejected']}",
        f"- LOO kept accuracy: {report['loo_kept_accuracy']:.4f}",
        "",
        "## confusion (true -> pred)",
        "",
        f"- metal -> metal {report['confusion']['metal']['metal']}, plastic {report['confusion']['metal']['plastic']}",
        f"- plastic -> metal {report['confusion']['plastic']['metal']}, plastic {report['confusion']['plastic']['plastic']}",
        "",
        "## cosine similarity",
        "",
        f"- max sim: min={report['max_sim']['min']:.4f} p5={report['max_sim']['p5']:.4f} median={report['max_sim']['median']:.4f} max={report['max_sim']['max']:.4f}",
        f"- same-class max: min={report['same_class_sim']['min']:.4f} median={report['same_class_sim']['median']:.4f}",
        f"- other-class max: median={report['other_class_sim']['median']:.4f} max={report['other_class_sim']['max']:.4f}",
        f"- margin same-other: min={report['margin']['min']:.4f} median={report['margin']['median']:.4f}",
        "",
        "## mistakes",
        "",
    ]
    if report["mistakes"]:
        for m in report["mistakes"]:
            lines.append(
                f"- {m['id']}: true={m['true']} pred={m['pred']} nn={m['nn_sim']:.4f} "
                f"metal={m['metal_sim']:.4f} plastic={m['plastic_sim']:.4f}"
            )
    else:
        lines.append("- none")
    lines.extend(["", "## LOO rejected at threshold", ""])
    if report["rejected_examples"]:
        for m in report["rejected_examples"]:
            lines.append(f"- {m['id']}: true={m['true']} max_sim={m['max_sim']:.4f} pred={m['pred']}")
    else:
        lines.append("- none")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    examples = load_examples(args.annotations)
    examples_root = args.annotations.parent
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print("loading SAM2 for example masks", flush=True)
    sam = build_sam2(args.sam_config, str(args.sam_ckpt), device=str(device))
    predictor = SAM2ImagePredictor(sam)
    crops, crop_boxes = load_crops(examples, examples_root, args.pad_ratio, predictor, args.debug_dir)
    del predictor
    del sam
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"device={device} n={len(crops)} pad_ratio={args.pad_ratio} image_size={args.image_size}", flush=True)
    features = extract_features(crops, args.model, args.image_size, args.batch_size, device)

    ids = [ex["id"] for ex in examples]
    labels = np.asarray([ex["class"] for ex in examples])
    files = np.asarray([ex["file"] for ex in examples])
    bboxes = np.asarray([ex["bbox_in_crop"] for ex in examples], dtype=np.float32)
    crop_boxes_arr = np.asarray(crop_boxes, dtype=np.int32)

    loo = leave_one_out(features, labels, ids, args.k, args.keep_percentile)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        features=features,
        labels=labels,
        ids=np.asarray(ids),
        files=files,
        bbox_in_crop=bboxes,
        crop_xywh=crop_boxes_arr,
        k=np.int32(args.k),
        pad_ratio=np.float32(args.pad_ratio),
        image_size=np.int32(args.image_size),
        reject_threshold=np.float32(loo["reject_threshold"]),
        model=np.asarray("dinov2-giant"),
        feature_type=np.asarray("cls_l2_sam_masked"),
    )

    report = {
        "model": "dinov2-giant",
        "feature_type": "cls_l2_sam_masked",
        "pad_ratio": args.pad_ratio,
        "image_size": args.image_size,
        "gallery": str(args.output),
        **{k: v for k, v in loo.items() if k != "records"},
        "records": loo["records"],
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    write_markdown_report(report, args.report.with_suffix(".md"))

    print(f"saved {args.output}")
    print(f"saved {args.report}")
    print(f"LOO accuracy={loo['accuracy']:.4f} threshold={loo['reject_threshold']:.6f} mistakes={len(loo['mistakes'])}")


if __name__ == "__main__":
    main()
