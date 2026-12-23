# sparse-vision-learner-challenge

Detect metal and plastic on a moving incineration-ash conveyor belt.

You get 100 labeled examples of metal, 100 labeled examples of plastic, and ~10 minutes of unlabeled belt video from our trial in Germany. Build a 2-class detector (`metal`, `plastic`) that generalizes to unseen belt footage.

## Data

All splits are separate recordings with no frame overlap:

- `data/unlabeled/belt_01.mp4` .. `belt_04.mp4`: 9.7 min unlabeled belt video (2,326 frames at 4 fps, 1280x702 / 1280x676). Use it however you want.
- `data/examples/metal/` and `data/examples/plastic/`: 100 cropped examples per class, each a distinct item with surrounding belt context.
- `data/examples/annotations.json`: `bbox_in_crop` (`[x, y, w, h]`), `area_px`, and `polygon_in_crop` for the 200 examples.
- `data/val.mp4`: 1.7 min validation video (409 frames at 4 fps, 1280x676).
- `data/val_annotations.json`: 20 single-frame detections (10 metal, 10 plastic) spread through `val.mp4`.

`val_annotations.json` is sparse on purpose so you cannot train on it. Unlabeled frames and other items in labeled frames are not negative examples.

## Setup

```bash
uv sync
uv run python predict.py --video data/val.mp4 --output predictions_val.json
uv run python evaluate.py --gt data/val_annotations.json --pred predictions_val.json
```

Requires Python >= 3.10. `pip install -e .` also works.

## How to submit

Fork this repo, build your solution, and open a pull request.

We will check out your PR branch and run your code on our hidden 2-minute test video:

```bash
uv sync
uv run python predict.py --video /path/to/hidden_test.mp4 --output predictions_test.json
uv run python evaluate.py --gt /path/to/hidden_test_gt.json --pred predictions_test.json --mode full
```

Every pickable metal and plastic item is labeled in the hidden test video. We score per-class precision, recall, F1, mAP@50, and metal/plastic confusion at IoU >= 0.50.

PR checklist:
- Keep the `predict.py --video ... --output ...` CLI working out of the box.
- Add any Python dependencies to `pyproject.toml` so `uv sync` installs everything needed.
- If your weights are larger than 50 MB, download them automatically in `predict.py` instead of committing them to git.
- Do not modify `data/` or `evaluate.py`.
- Put a short summary in the PR description:
  - Approach and why you chose it.
  - `val.mp4` score and inference speed (ms/frame and hardware; in production this runs on a Jetson at ~5-15 fps).
  - What did not work and what you would try next.
- Bonus: include your training and data-prep scripts so we can verify your method.

## Output format

`predict.py` writes JSON with `[x, y, w, h]` pixel boxes and 0-based `frame_index`:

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

## Rules

- Do not train on `val.mp4` or `val_annotations.json`, and do not hand-label `val.mp4`.
- Open-weight pretrained models (YOLO, RF-DETR, DINOv2, SAM, CLIP, etc.) are fine. List what you used in the PR.
