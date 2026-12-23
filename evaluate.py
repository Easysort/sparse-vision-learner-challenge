#!/usr/bin/env python3
"""Evaluate 2-class (metal / plastic) video detection predictions.

Supports two modes:
  - sparse: for data/val_annotations.json (20 partial single-frame targets).
            Measures recall, class accuracy, localization IoU, and pred density.
  - full:   for dense ground truth (hidden 2-minute test set).
            Measures per-class Precision, Recall, F1, AP@50, and confusion.

Usage:
    python evaluate.py --gt data/val_annotations.json --pred predictions_val.json
    python evaluate.py --gt hidden_test_gt.json --pred predictions_test.json --mode full
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

CLASSES = ("metal", "plastic")


def bbox_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def load_preds(path: Path, min_score: float) -> list[dict]:
    raw = json.loads(path.read_text())
    items = raw["predictions"] if isinstance(raw, dict) else raw
    out = []
    for p in items:
        score = float(p.get("score", 1.0))
        if score < min_score:
            continue
        cls = str(p["class"]).lower().strip()
        if cls not in CLASSES:
            continue
        bbox = [float(v) for v in p["bbox"]]
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            continue
        out.append(
            {
                "frame_index": int(p["frame_index"]),
                "class": cls,
                "bbox": bbox,
                "score": score,
            }
        )
    return out


def eval_sparse(gt: dict, preds: list[dict], iou_thr: float) -> dict:
    """Sparse evaluation on 20 single-frame targets (unlabeled regions are NOT negatives)."""
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for p in preds:
        by_frame[p["frame_index"]].append(p)

    anns = gt["annotations"]
    matched_exact = 0
    matched_any_cls = 0
    per_cls = {c: {"gt": 0, "hit": 0, "wrong_cls": 0, "ious": []} for c in CLASSES}
    rows = []

    for a in anns:
        fidx = int(a["frame_index"])
        gcls = a["class"]
        gbbox = [float(v) for v in a["bbox"]]
        per_cls[gcls]["gt"] += 1

        frame_preds = by_frame.get(fidx, [])
        # Best matching prediction of the SAME class
        best_same = None
        best_same_iou = 0.0
        # Best matching prediction of ANY class (to detect metal <-> plastic swaps)
        best_any = None
        best_any_iou = 0.0

        for p in frame_preds:
            iou = bbox_iou(gbbox, p["bbox"])
            if iou > best_any_iou:
                best_any_iou = iou
                best_any = p
            if p["class"] == gcls and iou > best_same_iou:
                best_same_iou = iou
                best_same = p

        if best_same is not None and best_same_iou >= iou_thr:
            status = "HIT"
            matched_exact += 1
            matched_any_cls += 1
            per_cls[gcls]["hit"] += 1
            per_cls[gcls]["ious"].append(best_same_iou)
            det_cls, det_iou, det_score = best_same["class"], best_same_iou, best_same["score"]
        elif best_any is not None and best_any_iou >= iou_thr:
            status = "WRONG_CLS"
            matched_any_cls += 1
            per_cls[gcls]["wrong_cls"] += 1
            det_cls, det_iou, det_score = best_any["class"], best_any_iou, best_any["score"]
        else:
            status = "MISS"
            det_cls = best_any["class"] if best_any else "-"
            det_iou = best_any_iou
            det_score = best_any["score"] if best_any else 0.0

        rows.append(
            {
                "id": a["id"],
                "frame_index": fidx,
                "gt_class": gcls,
                "status": status,
                "pred_class": det_cls,
                "iou": round(det_iou, 3),
                "score": round(det_score, 3),
                "frame_pred_count": len(frame_preds),
            }
        )

    num_frames = int(gt.get("num_frames") or max([r["frame_index"] for r in rows] + [0]) + 1)
    preds_per_frame = len(preds) / max(1, num_frames)
    all_ious = [iou for c in CLASSES for iou in per_cls[c]["ious"]]

    print(f"\n=== Sparse Validation Results (IoU >= {iou_thr:.2f}) ===")
    print(f"Matched (exact class): {matched_exact}/{len(anns)} ({100*matched_exact/max(1,len(anns)):.1f}%)")
    print(f"Localized (any class): {matched_any_cls}/{len(anns)} ({100*matched_any_cls/max(1,len(anns)):.1f}%)")
    if all_ious:
        print(f"Mean IoU (hits):       {sum(all_ious)/len(all_ious):.3f}")
    for c in CLASSES:
        s = per_cls[c]
        rec = 100 * s["hit"] / max(1, s["gt"])
        print(f"  {c:8s}: {s['hit']}/{s['gt']} ({rec:.1f}%) | wrong_cls={s['wrong_cls']}")
    print(f"Total predictions:     {len(preds)} across {num_frames} frames ({preds_per_frame:.2f} preds/frame)")
    if preds_per_frame > 15.0:
        print("WARNING: >15 predictions/frame! High recall from box spamming will fail precision on the full hidden test.")

    print("\nPer-target breakdown:")
    print(f"  {'ID':>3}  {'Frame':>5}  {'GT':<8}  {'Status':<9}  {'Pred':<8}  {'IoU':>5}  {'Score':>5}  {'#FramePreds':>11}")
    for r in rows:
        print(
            f"  {r['id']:>3}  {r['frame_index']:>5}  {r['gt_class']:<8}  {r['status']:<9}  "
            f"{r['pred_class']:<8}  {r['iou']:>5.3f}  {r['score']:>5.3f}  {r['frame_pred_count']:>11}"
        )

    return {
        "mode": "sparse",
        "recall": matched_exact / max(1, len(anns)),
        "localized_recall": matched_any_cls / max(1, len(anns)),
        "preds_per_frame": preds_per_frame,
        "per_class": {c: {k: v for k, v in per_cls[c].items() if k != "ious"} for c in CLASSES},
    }


def compute_ap(recalls: list[float], precisions: list[float]) -> float:
    if not recalls:
        return 0.0
    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def eval_full(gt: dict, preds: list[dict], iou_thr: float, min_area: float) -> dict:
    """Full dense evaluation for the hidden 2-minute test set."""
    gt_by_frame_cls: dict[tuple[int, str], list[dict]] = defaultdict(list)
    gt_by_frame: dict[int, list[dict]] = defaultdict(list)
    gt_counts = {c: 0 for c in CLASSES}

    for a in gt["annotations"]:
        area = float(a.get("area_px", a["bbox"][2] * a["bbox"][3]))
        if area < min_area:
            continue
        fidx = int(a["frame_index"])
        cls = a["class"]
        if cls not in CLASSES:
            continue
        entry = {"bbox": [float(v) for v in a["bbox"]], "class": cls, "matched": False}
        gt_by_frame_cls[(fidx, cls)].append(entry)
        gt_by_frame[fidx].append(entry)
        gt_counts[cls] += 1

    # Filter predictions by min_area if requested
    filt_preds = [p for p in preds if (p["bbox"][2] * p["bbox"][3]) >= min_area]

    metrics = {}
    print(f"\n=== Full Test Evaluation (IoU >= {iou_thr:.2f}, min_area >= {min_area:.0f} px^2) ===")
    f1s = []
    aps = []

    for cls in CLASSES:
        cls_preds = sorted([p for p in filt_preds if p["class"] == cls], key=lambda x: -x["score"])
        matched_flags: dict[tuple[int, int], bool] = {}
        tp_list, fp_list = [], []
        tp = fp = 0
        for p in cls_preds:
            fidx = p["frame_index"]
            gts = gt_by_frame_cls.get((fidx, cls), [])
            best_i = -1
            best_iou = 0.0
            for gi, g in enumerate(gts):
                if matched_flags.get((fidx, gi)):
                    continue
                iou = bbox_iou(p["bbox"], g["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_i = gi
            if best_i >= 0 and best_iou >= iou_thr:
                matched_flags[(fidx, best_i)] = True
                tp += 1
                tp_list.append(1)
                fp_list.append(0)
            else:
                fp += 1
                tp_list.append(0)
                fp_list.append(1)

        n_gt = gt_counts[cls]
        fn = n_gt - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / n_gt if n_gt else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

        # AP@iou_thr
        cum_tp = cum_fp = 0
        recalls, precisions = [], []
        for t, f in zip(tp_list, fp_list):
            cum_tp += t
            cum_fp += f
            recalls.append(cum_tp / max(1, n_gt))
            precisions.append(cum_tp / max(1, cum_tp + cum_fp))
        ap = compute_ap(recalls, precisions)

        f1s.append(f1)
        aps.append(ap)
        metrics[cls] = {"gt": n_gt, "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "ap50": ap}
        print(
            f"  {cls:8s}: P={100*prec:5.1f}%  R={100*rec:5.1f}%  F1={100*f1:5.1f}%  AP50={100*ap:5.1f}%  "
            f"(TP={tp}, FP={fp}, FN={fn}, GT={n_gt})"
        )

    # Cross-class confusion on class-agnostic matches
    conf = {("metal", "metal"): 0, ("metal", "plastic"): 0, ("plastic", "metal"): 0, ("plastic", "plastic"): 0}
    for fidx, gts in gt_by_frame.items():
        fps = sorted([p for p in filt_preds if p["frame_index"] == fidx], key=lambda x: -x["score"])
        used = set()
        for p in fps:
            best_gi, best_iou = -1, 0.0
            for gi, g in enumerate(gts):
                if gi in used:
                    continue
                iou = bbox_iou(p["bbox"], g["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_gi >= 0 and best_iou >= iou_thr:
                used.add(best_gi)
                conf[(gts[best_gi]["class"], p["class"])] += 1

    tot_matched = sum(conf.values())
    cls_acc = (conf[("metal", "metal")] + conf[("plastic", "plastic")]) / max(1, tot_matched)
    macro_f1 = sum(f1s) / len(f1s)
    m_ap50 = sum(aps) / len(aps)

    print(f"  Macro F1:       {100*macro_f1:5.1f}%")
    print(f"  mAP@50:         {100*m_ap50:5.1f}%")
    print(
        f"  Class accuracy: {100*cls_acc:5.1f}% "
        f"(M->P swaps={conf[('metal', 'plastic')]}, P->M swaps={conf[('plastic', 'metal')]})"
    )

    return {
        "mode": "full",
        "macro_f1": macro_f1,
        "mAP50": m_ap50,
        "class_accuracy": cls_acc,
        "per_class": metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate metal/plastic video detections.")
    ap.add_argument("--gt", type=Path, required=True, help="Ground-truth JSON (val_annotations.json or full test GT)")
    ap.add_argument("--pred", type=Path, required=True, help="Predictions JSON produced by predict.py")
    ap.add_argument("--mode", choices=("auto", "sparse", "full"), default="auto")
    ap.add_argument("--iou", type=float, default=0.50, help="IoU threshold (default: 0.50)")
    ap.add_argument("--min-score", type=float, default=0.0, help="Drop predictions below this confidence score")
    ap.add_argument("--min-area", type=float, default=0.0, help="Min bbox area in px^2 (full mode only)")
    args = ap.parse_args()

    gt = json.loads(args.gt.read_text())
    preds = load_preds(args.pred, args.min_score)

    mode = args.mode
    if mode == "auto":
        mode = "sparse" if "sparse" in str(gt.get("note", "")).lower() or len(gt.get("annotations", [])) <= 50 else "full"

    if mode == "sparse":
        eval_sparse(gt, preds, args.iou)
    else:
        eval_full(gt, preds, args.iou, args.min_area)


if __name__ == "__main__":
    main()
