# Sparse Vision Learner Challenge — Easysort ML Assignment

## Context

Easysort builds vision-guided sorting robots for recycling and incineration-ash plants.
This dataset comes from a real industrial conveyor belt trial in Germany: a moving belt carrying incineration bottom ash with **metal** and **plastic** impurities that a robot arm needs to detect and pick.

Your goal is to build a **2-class object detector (`metal`, `plastic`)** that runs on conveyor belt video—using **only 100 labeled examples per class** plus **~10 minutes of unlabeled belt video**.

---

## Dataset (`data/`)

All splits come from **separate recordings** (no frame overlap between splits):

| Path | Contents |
|---|---|
| `data/unlabeled/belt_01.mp4` – `belt_04.mp4` | ~9.7 min total of unlabeled conveyor belt video across 4 continuous clips (2,326 frames @ 4 fps, `1280×702` / `1280×676`). Use them however you want (self-training, pseudo-labeling, background modeling, copy-paste augmentation, etc.). |
| `data/examples/metal/` | 100 distinct metal items (`metal_001.jpg` – `metal_100.jpg`), cropped with surrounding belt context. |
| `data/examples/plastic/` | 100 distinct plastic/cloth items (`plastic_001.jpg` – `plastic_100.jpg`), cropped with surrounding belt context. |
| `data/examples/annotations.json` | Exact `bbox_in_crop` (`[x, y, w, h]`), `area_px`, and `polygon_in_crop` mask for each of the 200 examples. |
| `data/val.mp4` | ~1.7 min validation video (409 frames @ 4 fps, `1280×676`). |
| `data/val_annotations.json` | **20 sparse single-frame detections** (10 metal, 10 plastic) spread across `val.mp4`. |

> **Important about `val_annotations.json`:**
> Only 20 objects across the 2-minute validation video are annotated—by design, so you cannot train on the validation set. Unlabeled frames and other objects in labeled frames are **not** negative examples. Use `val` strictly as a sanity check.

### Hidden test evaluation

When you submit, we will run your `predict.py` on a **held-out 2-minute test video** from the same belt with **all pickable metal and plastic items annotated**, and score it with `evaluate.py --mode full` (per-class precision, recall, F1, and metal↔plastic confusion at IoU ≥ 0.50).

---

## Quickstart

```bash
uv sync

# Run the stub predictor on val.mp4
uv run python predict.py --video data/val.mp4 --output predictions_val.json

# Check sparse validation metrics
uv run python evaluate.py --gt data/val_annotations.json --pred predictions_val.json
```

(Plain `pip install -e .` works too; Python ≥ 3.10.)

---

## Submission Contract

Keep this CLI working so we can evaluate your solution directly on the hidden 2-minute test video:

```bash
python predict.py --video /path/to/test.mp4 --output /path/to/predictions.json
```

Output JSON format (`[x, y, w, h]` in pixels, 0-based `frame_index`):

```json
{
  "video": "val.mp4",
  "predictions": [
    {
      "frame_index": 21,
      "class": "metal",
      "bbox": [612.0, 310.5, 84.0, 52.0],
      "score": 0.91
    }
  ]
}
```

### Rules & Expectations

- **Do not hand-label `val.mp4` or train on `val_annotations.json`.**
- Pretrained open-weight backbones/foundation models (YOLO, RF-DETR, DINOv2, SAM, CLIP, etc.) are fair game. Please document what you used.
- **Practicality matters:** in production this runs live on an edge GPU (Jetson) at ~5–15 fps. Mention your inference speed (ms/frame and hardware) and any tradeoffs you made.
- Keep your submission reproducible: include training/data-prep code, instructions to run inference, and a short write-up (`NOTES.md` or updated `README.md`) covering:
  1. Your approach and why you chose it.
  2. What worked, what failed, and failure modes you saw on `val.mp4`.
  3. What you would do next with a week and more data/compute.
