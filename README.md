# Conveyor-belt metal / plastic pre-annotation and YOLO dataset

This repo uses a DINOv2 gallery, SAM2 automatic segmentation, and hard-threshold filtering to extract `metal` / `plastic` candidates from conveyor-belt videos. The candidates are then tracked with SAM2, exported to CVAT, manually corrected, and converted into YOLO training data.


## Current layout

```text
.
├── build_dinov2_gallery.py     # Build a DINOv2 gallery from 200 examples and generate masks
├── generate_candidates.py      # SAM2 auto-segmentation + DINOv2 classification + hard-threshold filter
├── track_candidates.py         # Link kept candidates into SAM2 video tracks
├── export_cvat.py              # Export CVAT for video 1.1 XML
├── data/                       # Official challenge source data
│   ├── unlabeled/              # belt_01.mp4 .. belt_04.mp4
│   ├── examples/               # 100 metal + 100 plastic examples
│   ├── val.mp4
│   └── val_annotations.json
├── gallery/                    # DINOv2 gallery and threshold report
├── candidates_final_1.0/       # First hard-threshold candidate set, from Google Drive
├── candidates_final_2.0/       # Retuned thresholds on top of 1.0, from Google Drive
├── outputs/                    # CVAT XML, preview frames, review lists
├── datasets/                   # YOLO train set, downloaded from Google Drive
│   ├── belt_01/ .. belt_04/    # YOLO data exported after manual CVAT correction
│   ├── val.mp4                 # Validation video
│   └── val_annotations.json    # Sparse validation labels
└── models/                     # YOLO pretrained weights
```

`data/` is included in this repository. `datasets/`, `candidates_final_1.0/`, and `candidates_final_2.0/` are not stored in git. Download them from Google Drive and extract them into the repo root:


## What `candidates_final` means

There is no standalone `candidates_final/` directory. The results are stored in:

- `candidates_final_1.0/`
- `candidates_final_2.0/`

After download, extract them into the repo root so both `candidates_final_1.0/` and `candidates_final_2.0/` exist.

Both are outputs of `generate_candidates.py`. The pipeline is:

1. Extract frames from the source videos
2. Run SAM2 automatic segmentation every 4 frames and keep the masks
3. Classify each mask with the DINOv2 gallery
4. Apply the hard thresholds in `generate_candidates.py` and keep only high-confidence `metal` / `plastic`

The hard thresholds live in `decide_keep()` and the CLI defaults of `generate_candidates.py`:

| Rule | Current `generate_candidates.py` default |
|---|---|
| DINOv2 reject | `max_sim < reject_threshold` (gallery leave-one-out 5th percentile, about 0.436) |
| Class margin | `min_margin = 0.08` |
| kNN vote | `min_vote = 4` |
| Metal similarity / margin | `metal_min_sim = 0.64`, `metal_min_margin = 0.10` |
| Plastic similarity | `plastic_min_sim = 0.62` |
| Metal shape | circularity `<= 0.28`, or solidity `<= 0.60`, or aspect ratio `>= 2.5` |
| Brown stone | `S >= 30` and `V < 150` |
| White plastic | `V >= 170`, `S <= 30`, `bright >= 0.40` |
| Crumpled plastic | `std >= 42`, `V >= 170`, `S <= 30`, `bright >= 0.35` |
| Pale stone | circularity `>= 0.80` and contrast `< 10.2`, or contrast `< 9.5` and `V < 220` |

Each video writes:

- `all_candidates.json`: all SAM2 candidates after geometric filtering, with classification results
- `kept.json`: candidates kept after the hard-threshold filter
- `summary.json`: keep counts and the recorded thresholds
- `crops/`: gray-background crops from each mask
- `kept_contact.jpg`: contact sheet of kept samples

### `candidates_final_1.0`

First full run. The current default hard thresholds in `generate_candidates.py` match the keep decisions in `candidates_final_1.0`.

| Video | Kept | metal | plastic |
|---|---:|---:|---:|
| belt_01 | 866 | 84 | 782 |
| belt_02 | 180 | 43 | 137 |
| belt_03 | 146 | 48 | 98 |
| belt_04 | 94 | 19 | 75 |

### `candidates_final_2.0`

Reclassified on the same SAM2 crops as `candidates_final_1.0`. In `summary.json`, `reclass_only: true`, and `raw_masks` / `geom_kept` match 1.0. The keep thresholds were loosened so more plastic and metal candidates survive:

| Video | Kept | metal | plastic |
|---|---:|---:|---:|
| belt_01 | 980 | 113 | 867 |
| belt_02 | 559 | 37 | 522 |
| belt_03 | 259 | 82 | 177 |
| belt_04 | 183 | 34 | 149 |

2.0 also marks a small number of 1.0 keeps as `review_drop` and removes them. The current `generate_candidates.py` still implements the 1.0 rules, so a fresh rerun reproduces 1.0. The threshold fields in `candidates_final_2.0/*/summary.json` still store the 1.0 values; the actual 2.0 keep decisions are in that directory's `kept.json`.

Tracking, CVAT export, and manual correction used the 2.0 candidates.

## What `datasets` contains

`datasets/` stores the YOLO training data and the validation/test data. This folder is not uploaded to git. Download it from the same Google Drive link as `candidates_final_1.0/` and `candidates_final_2.0/`:

```text
https://drive.google.com/file/d/1P_DuY61WEANyK4IFfSxhSAx2RdwYzwBD/view?usp=sharing, https://drive.google.com/file/d/1TR8QwmEYrEP1wsie-oNfJFVYtdqUFL7L/view?usp=sharing https://drive.google.com/file/d/1dDEwCVljCtjIW78JXdkUmUqqLoul4FWZ/view?usp=sharing https://drive.google.com/file/d/1g1UJYWhs51Qd6o2X_h-6jlWW6qT9KYnb/view?usp=sharing https://drive.google.com/file/d/1uogW0JiU56caeSomauDPb76_pspb6x1t/view?usp=sharing https://drive.google.com/file/d/1wUPzTbKWyX_gckCDhxGE0qmZGMrRVax2/view?usp=sharing
```

After download, extract the files so the repo contains `datasets/belt_01` .. `datasets/belt_04`.

The training data is split by video. Each split is YOLO format exported after manual CVAT correction:

```text
datasets/belt_01/
├── data.yaml
├── train.txt
├── images/train/frame_XXXXXX.png
└── labels/train/frame_XXXXXX.txt
```

In `data.yaml`, the classes are `0: metal` and `1: plastic`. `train.txt` lists the training image paths. Label files use YOLO boxes: `class cx cy w h`, with normalized coordinates. Frames with no objects may have no matching `.txt`.

Current size:

| Directory | Images | Labeled frames | Boxes (metal / plastic) |
|---|---:|---:|---|
| `datasets/belt_01` | 732 | 592 | 4827 (732 / 4095) |
| `datasets/belt_02` | 571 | 502 | 2041 (235 / 1806) |
| `datasets/belt_03` | 572 | 468 | 996 (422 / 574) |
| `datasets/belt_04` | 451 | 343 | 678 (165 / 513) |

Validation/test set:

- `datasets/val.mp4`: validation video
- `datasets/val_annotations.json`: sparse labels for 20 single-frame objects (10 metal, 10 plastic)

Under the challenge rules, the validation set is for evaluation only and must not be used for training.

## How the YOLO dataset was built

Source videos are in `data/unlabeled/`. The 200 examples are in `data/examples/`.

1. `python build_dinov2_gallery.py`  
   Generate a mask for each of the 200 examples, extract DINOv2 features, and write `gallery/dinov2_giant.npz`.

2. `python generate_candidates.py --videos belt_01 belt_02 belt_03 belt_04 --frame-stride 4 --out-dir candidates_final_1.0`  
   Sample every 4th source frame, run SAM2 automatic segmentation, then classify with the gallery and keep metal / plastic with hard thresholds. `candidates_final_2.0` is the retuned re-filter of the 1.0 crops.

3. `python track_candidates.py --candidates-dir candidates_final_2.0 --out-dir tracks`  
   Use SAM2 to link kept candidates into tracks.

4. `python export_cvat.py --tracks-dir tracks --out-dir outputs`  
   Export `outputs/cvat/belt_01.xml` .. `belt_04.xml`.

5. Import into CVAT, correct the labels by hand, then export YOLO format to `datasets/belt_01` .. `datasets/belt_04`. Keep using `datasets/val.mp4` and `datasets/val_annotations.json` for validation.

## Environment

Requires Python >= 3.10, an NVIDIA GPU, and CUDA. The server environment was conda `sam2dino`:

- `torch 2.6.0+cu124`
- `torchvision 0.21.0+cu124`
- `transformers`
- `opencv`
- `pillow`
- `numpy`
- `huggingface_hub`
- SAM-2 (`facebookresearch/sam2`)

Install example:

```bash
conda create -n sam2dino python=3.10 -y
conda activate sam2dino

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers opencv-python-headless pillow numpy huggingface_hub

git clone https://github.com/facebookresearch/sam2.git
pip install -e ./sam2
```

## Download models

Place weights at the fixed in-repo paths. The scripts load these defaults.

```bash
# SAM2.1 Hiera Large, about 0.9 GB. sam2.1_hiera_large.pt is required.
hf download facebook/sam2.1-hiera-large --local-dir models/sam2.1-hiera-large

# DINOv2 giant, about 4.3 GB
hf download facebook/dinov2-giant --local-dir models/dinov2-giant
```

Then check:

```bash
ls -lh models/sam2.1-hiera-large/sam2.1_hiera_large.pt
ls -lh models/dinov2-giant/model.safetensors
```

The default SAM2 config name is `configs/sam2.1/sam2.1_hiera_l.yaml`. It comes from the installed `sam2` package and does not need a separate download.

`models/` already contains YOLO pretrained weights: `yolo11n.pt`, `yolo11s.pt`, `yolo26n.pt`, `yolo26s.pt`. SAM2 and DINOv2 weights still need to be downloaded into the paths above.

## Rerun the pre-annotation pipeline
Run these commands from the repo root. On a multi-GPU machine, set `CUDA_VISIBLE_DEVICES=0` to pick a GPU. First make sure `data/unlabeled` and `data/examples` can see the source data.

### 1. Build the DINOv2 gallery

```bash
python build_dinov2_gallery.py
```

Later classification fails without `gallery/dinov2_giant.npz`. This gallery is already built in the current repo.

### 2. Preview on a small clip, then generate full candidates

Start with the first 100 frames of `belt_01` and check that stones are not being kept in large numbers:

```bash
python generate_candidates.py \
  --videos belt_01 \
  --max-frames 100 \
  --frame-stride 4 \
  --out-dir candidates_preview
```

If the preview looks right, run all four videos:

```bash
python generate_candidates.py \
  --videos belt_01 belt_02 belt_03 belt_04 \
  --frame-stride 4 \
  --out-dir candidates_final_1.0
```

Default SAM2 and geometric-filter parameters:

| Parameter | Value |
|---|---|
| `points_per_side` | 48 |
| `pred_iou_thresh` | 0.62 |
| `stability_score_thresh` | 0.86 |
| `min-area` | 160 |
| `max-area` | 28000 |
| `frame-stride` | 4 |

### 3. SAM2 tracking

Read `kept.json` for each video and track in 120-frame chunks with 16-frame overlap.

```bash
python track_candidates.py \
  --videos belt_01 belt_02 belt_03 belt_04 \
  --candidates-dir candidates_final_2.0 \
  --out-dir tracks
```

### 4. Export CVAT XML

```bash
python export_cvat.py \
  --videos belt_01 belt_02 belt_03 belt_04 \
  --tracks-dir tracks \
  --out-dir outputs
```

The XML is CVAT for video 1.1: one `<track>` per object, `label` is `metal` or `plastic`, and `source="auto"`.

## Import into CVAT

1. Create a task for each video in CVAT, with labels `metal` and `plastic`
2. Open the task: `Actions` → `Upload annotations`
3. Choose format `CVAT 1.1`
4. Upload a file such as `outputs/cvat/belt_01.xml`

Upload overwrites existing annotations on that task, so back them up first. After manual correction, export YOLO format to `datasets/`.


