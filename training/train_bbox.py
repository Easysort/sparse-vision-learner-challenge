#!/usr/bin/env python3
"""在传送带 bbox 数据集上训练 YOLO 检测模型。

流程：
1. 读取 datasets/bbox 下四条皮带的训练图片和标签。
2. 按 val_ratio 从训练帧里划出内部验证集（绝不使用官方 val.mp4）。
3. 把图片链接/复制到 runs/data/bbox，并写出 YOLO 所需的 data.yaml。
4. 调用 Ultralytics YOLO 开始训练。
5. 把 loss / 指标曲线和其他训练图复制到 logs/bbox/<name>/。

示例：
    python train_bbox.py --list-models
    python train_bbox.py --model yolo26n --epochs 100 --imgsz 1280 --batch 8 --device 0 --degrees 10
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path


# 脚本可能在仓库根目录，也可能在 training/ 子目录
_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if _HERE.name == "training" else _HERE
DEFAULT_DATA = ROOT / "datasets" / "bbox"
DEFAULT_MODELS = ROOT / "models"
# 四条皮带各自是独立的 YOLO 子集，训练前会合并成一份
BELTS = ("belt_01", "belt_02", "belt_03", "belt_04")
NAMES = {0: "metal", 1: "plastic"}


def parse_args(*, filtered=False) -> argparse.Namespace:
    """解析命令行参数。"""
    ap = argparse.ArgumentParser(description="Train a YOLO bbox model on datasets/bbox.")
    ap.add_argument("--model", default="yolo26n", help="Weight name or path. Names are resolved under models/.")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280)
    # -1 表示 AutoBatch，按当前 GPU 显存自动取尽量大的 batch
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    # 内部验证集比例；官方 val 视频只用于最终评测，不参与训练
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Hold out this fraction of labeled training frames. The official val video is never used.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--project", type=Path, default=ROOT / "runs" / "bbox")
    ap.add_argument("--logs-dir", type=Path, default=ROOT / "logs" / "bbox", help="Directory for loss/metric plots and results.csv.")
    ap.add_argument("--name", default="exp")
    ap.add_argument("--patience", type=int, default=30)
    # 训练时随机旋转角度范围，单位是度；10 表示 -10° 到 +10°
    ap.add_argument("--degrees", type=float, default=10.0, help="Random rotation range in degrees.")
    ap.add_argument("--translate", type=float, default=0.1, help="Random translation fraction.")
    ap.add_argument("--scale", type=float, default=0.5, help="Random scale gain.")
    ap.add_argument("--shear", type=float, default=0.0, help="Random shear range in degrees.")
    ap.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue augmentation.")
    ap.add_argument("--hsv-s", type=float, default=0.7, help="HSV saturation augmentation.")
    ap.add_argument("--hsv-v", type=float, default=0.4, help="HSV value augmentation.")
    ap.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability.")
    ap.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability.")
    ap.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability.")
    ap.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic in the last N epochs.")
    ap.add_argument("--mixup", type=float, default=0.0, help="MixUp augmentation probability.")
    # 只整理 YOLO 数据集，不启动训练
    ap.add_argument("--prepare-only", action="store_true", help="Build the YOLO dataset and exit without training.")
    ap.add_argument("--list-models", action="store_true")
    if filtered:
        ap.add_argument("--prepared-root", type=Path, default=ROOT / "runs/data/bbox")
        ap.set_defaults(epochs=400, patience=50, degrees=15, scale=0.4, shear=2.0,
                        hsv_s=0.5, mosaic=0.5, close_mosaic=20)
    return ap.parse_args()


def list_models(models_dir: Path) -> list[Path]:
    """列出 models/ 目录下所有 .pt 权重。"""
    if not models_dir.exists():
        return []
    return sorted(p for p in models_dir.glob("*.pt") if p.is_file())


def resolve_model(model: str, models_dir: Path) -> Path:
    """把 --model 解析成实际权重路径。

    支持直接给路径、只给文件名、或不带 .pt 后缀的名字。
    找不到时列出 models/ 里现有权重，方便排查。
    """
    raw = Path(model)
    candidates = [raw]
    if raw.suffix != ".pt":
        candidates.append(Path(str(raw) + ".pt"))
    candidates.extend([models_dir / raw.name, models_dir / f"{raw.name}.pt" if raw.suffix != ".pt" else models_dir / raw.name])
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    available = ", ".join(p.name for p in list_models(models_dir)) or "(none)"
    raise FileNotFoundError(f"Model not found: {model}. Available in {models_dir}: {available}")


def polygon_to_box(parts: list[str]) -> str | None:
    """把一行 YOLO polygon（class x1 y1 x2 y2 ...）转成 bbox（class cx cy w h）。

    坐标已归一化到 0-1。点数不足、不是偶数个坐标、或宽高非法时返回 None。
    """
    cls = int(float(parts[0]))
    coords = [float(v) for v in parts[1:]]
    if len(coords) < 6 or len(coords) % 2:
        return None
    xs = coords[0::2]
    ys = coords[1::2]
    # 用多边形外接矩形作为检测框
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    return f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {w:.6f} {h:.6f}"


def convert_label(src: Path) -> tuple[str, int]:
    """读取一张图的标签，统一成 YOLO bbox 文本。

    - 文件不存在：当作无目标，返回空字符串（负样本）。
    - 已经是 5 列 bbox：原样保留。
    - 超过 5 列：按 polygon 转成外接框。
    返回 (标签文本, 本次转换的 polygon 行数)。
    """
    if not src.exists():
        return "", 0
    lines = []
    converted = 0
    for raw in src.read_text().splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        if len(parts) == 5:
            lines.append(" ".join(parts))
            continue
        box = polygon_to_box(parts)
        if box is None:
            continue
        lines.append(box)
        converted += 1
    text = ("\n".join(lines) + "\n") if lines else ""
    return text, converted


def collect_images(data_root: Path) -> list[tuple[str, Path]]:
    """收集四条皮带 images/train 下的 png/jpg，返回 (皮带名, 图片路径)。"""
    samples = []
    for belt in BELTS:
        image_dir = data_root / belt / "images" / "train"
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing images: {image_dir}")
        for path in sorted(image_dir.glob("*.png")) + sorted(image_dir.glob("*.jpg")):
            samples.append((belt, path))
    if not samples:
        raise FileNotFoundError(f"No training images under {data_root}")
    return samples


def link_or_copy(src: Path, dst: Path) -> None:
    """优先用符号链接指向原图，失败时再复制，避免重复占磁盘。

    先写到临时文件再原子替换，避免训练进程读到一半发现图片路径消失。
    """
    if not src.exists():
        raise FileNotFoundError(f"Missing source image: {src}")
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()
    try:
        tmp.symlink_to(src.resolve())
    except OSError:
        shutil.copy2(src, tmp)
    tmp.replace(dst)
    if not dst.exists():
        raise FileNotFoundError(f"Failed to place image: {dst} -> {src}")


def write_text_atomic(path: Path, text: str) -> None:
    """先写临时文件再替换，避免读到写了一半的标签。"""
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def refresh_dataset_dir(out_root: Path) -> None:
    """准备输出目录，但不要整树删除，以免正在训练的进程读不到图片。"""
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)


def cleanup_dataset_dir(out_root: Path, keep: set[Path]) -> None:
    """删掉本次划分不再使用的旧图片/标签，并清掉 Ultralytics 缓存。"""
    for cache_name in ("train.cache", "val.cache"):
        cache_path = out_root / "labels" / cache_name
        if cache_path.exists():
            cache_path.unlink()
    for split in ("train", "val"):
        for folder in (out_root / "images" / split, out_root / "labels" / split):
            for path in folder.iterdir():
                if path in keep:
                    continue
                if path.is_symlink() or path.is_file():
                    path.unlink()


# 训练日志里需要保留的图和表格；权重仍留在 runs/ 下
LOG_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".csv", ".yaml"}


def export_training_logs(save_dir: Path, logs_dir: Path) -> list[Path]:
    """把一次训练的 loss/指标图、曲线和 results.csv 复制到 logs 目录。"""
    logs_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    if not save_dir.exists():
        return copied
    for src in sorted(save_dir.iterdir()):
        if not src.is_file() or src.suffix.lower() not in LOG_SUFFIXES:
            continue
        dst = logs_dir / src.name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def refresh_result_plots(csv_path: Path) -> None:
    """根据 results.csv 重新画 loss 和指标曲线。"""
    if not csv_path.exists():
        return
    try:
        from ultralytics.utils.plotting import plot_results

        plot_results(file=str(csv_path))
    except Exception as exc:
        print(f"warning: failed to plot {csv_path}: {exc}")


def attach_log_callbacks(model, logs_dir: Path) -> None:
    """每个 epoch 结束后把最新 results.csv 和曲线同步到 logs。"""

    def on_fit_epoch_end(trainer) -> None:
        save_dir = Path(trainer.save_dir)
        csv_src = save_dir / "results.csv"
        if csv_src.exists():
            logs_dir.mkdir(parents=True, exist_ok=True)
            csv_dst = logs_dir / "results.csv"
            shutil.copy2(csv_src, csv_dst)
            refresh_result_plots(csv_dst)
        export_training_logs(save_dir, logs_dir)

    def on_train_end(trainer) -> None:
        copied = export_training_logs(Path(trainer.save_dir), logs_dir)
        refresh_result_plots(logs_dir / "results.csv")
        print(f"saved {len(copied)} training log files to {logs_dir}")

    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)


def prepare_dataset(data_root: Path, out_root: Path, val_ratio: float, seed: int,
                    *, write_image=link_or_copy) -> Path:
    """把四条皮带合并成 Ultralytics 可直接训练的 YOLO 数据集。

    输出目录结构：
        out_root/images/{train,val}/
        out_root/labels/{train,val}/
        out_root/data.yaml
    图片文件名会加上皮带前缀，避免不同视频的同名帧互相覆盖。
    """
    samples = collect_images(data_root)
    rng = random.Random(seed)
    order = list(range(len(samples)))
    rng.shuffle(order)
    # 至少留 1 张做内部验证；样本太少时不划验证集
    n_val = max(1, int(round(len(samples) * val_ratio))) if len(samples) > 1 else 0
    val_idx = set(order[:n_val])

    # 原地更新，避免 rmtree 把正在训练的图片路径删掉
    refresh_dataset_dir(out_root)
    keep: set[Path] = set()

    converted_files = 0
    converted_objects = 0
    for i, (belt, image) in enumerate(samples):
        split = "val" if i in val_idx else "train"
        stem = f"{belt}_{image.stem}"
        image_dst = out_root / "images" / split / f"{stem}{image.suffix}"
        label_dst = out_root / "labels" / split / f"{stem}.txt"
        write_image(image, image_dst)
        label_src = data_root / belt / "labels" / "train" / f"{image.stem}.txt"
        text, converted = convert_label(label_src)
        write_text_atomic(label_dst, text)
        keep.add(image_dst)
        keep.add(label_dst)
        if converted:
            converted_files += 1
            converted_objects += converted

    cleanup_dataset_dir(out_root, keep)
    missing = [path for path in keep if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and not path.exists()]
    if missing:
        raise FileNotFoundError(f"Prepared dataset is missing {len(missing)} images, e.g. {missing[0]}")

    yaml_path = out_root / "data.yaml"
    write_text_atomic(
        yaml_path,
        "path: {}\ntrain: images/train\nval: images/val\nnames:\n  0: metal\n  1: plastic\n".format(out_root.resolve()),
    )
    print(f"prepared {len(samples)} images, val={n_val}, yaml={yaml_path}")
    if converted_objects:
        print(
            f"converted {converted_objects} polygon rows in {converted_files} label files to bbox; "
            "datasets/bbox currently stores polygons"
        )
    return yaml_path


def main() -> None:
    """入口：列模型 / 只准备数据 / 准备数据并训练。"""
    args = parse_args()
    if args.list_models:
        models = list_models(args.models_dir)
        if not models:
            print(f"no .pt files in {args.models_dir}")
            return
        for path in models:
            # 文件名以 -seg 结尾的是分割权重
            kind = "seg" if path.stem.endswith("-seg") else "bbox"
            print(f"{path.name}\t{kind}")
        return

    model_path = resolve_model(args.model, args.models_dir)
    # 检测脚本拒绝分割权重，避免任务类型对不上
    if model_path.stem.endswith("-seg"):
        raise SystemExit(f"{model_path.name} is a segmentation weight. Use train_seg.py for that model.")
    # 每个实验用独立数据目录，避免多个检测进程同时重建时互相删掉图片链接
    data_out = ROOT / "runs" / "data" / "bbox" / args.name
    if args.prepare_only:
        prepare_dataset(
            args.data_root,
            data_out,
            args.val_ratio,
            args.seed,
        )
        return

    data_yaml = prepare_dataset(
        args.data_root,
        data_out,
        args.val_ratio,
        args.seed,
    )
    # 训练时才导入 ultralytics，方便 --list-models / --prepare-only 在无该依赖时也能跑
    from ultralytics import YOLO

    logs_dir = args.logs_dir / args.name
    print(f"training bbox model {model_path}")
    print(f"training plots will be saved to {logs_dir}")
    model = YOLO(str(model_path))
    attach_log_callbacks(model, logs_dir)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        patience=args.patience,
        degrees=args.degrees,  # 旋转增强，默认 ±10°
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        fliplr=args.fliplr,
        flipud=args.flipud,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        mixup=args.mixup,
        seed=args.seed,
        exist_ok=True,
        plots=True,  # 生成 results 曲线、混淆矩阵、PR/F1 曲线等
    )
    # 训练正常结束或中途已写出部分结果时，再同步一次，避免漏图
    trainer = getattr(model, "trainer", None)
    save_dir = Path(trainer.save_dir) if trainer is not None and getattr(trainer, "save_dir", None) else None
    if save_dir is not None and save_dir.exists():
        copied = export_training_logs(save_dir, logs_dir)
        refresh_result_plots(logs_dir / "results.csv")
        print(f"saved {len(copied)} training log files to {logs_dir}")


if __name__ == "__main__":
    main()
