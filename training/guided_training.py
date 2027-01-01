"""Filtered YOLO runs from architecture YAML, using the filter_preview_v4 recipes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def _byte(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def filter_frame(image, method):
    """Transform a BGR frame without changing its geometry or using annotations."""
    light, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
    f = light.astype(np.float32)

    def mean(x):
        return cv2.blur(x, (13, 13))

    m = mean(f)
    var = np.maximum(mean(f * f) - m * m, 0)
    k = var / (var + 81)
    g = mean(k) * f + mean((1 - k) * m)
    if method == "blackhat":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        dark = cv2.morphologyEx(_byte(g), cv2.MORPH_BLACKHAT, kernel)
        lab = cv2.merge([_byte(g - 0.65 * dark), a, b])
    elif method == "lab_usm":
        lab = cv2.merge([_byte(g), a, b]).astype(np.float32)
        clahe = cv2.createCLAHE(1.6, (12, 7))
        v = 0.6 * lab[:, :, 0] + 0.4 * clahe.apply(_byte(g))
        detail = v - cv2.GaussianBlur(v, (0, 0), 1.8)
        lab[:, :, 0] = v + 0.95 * detail * np.clip((abs(detail) - 2) / 6, 0, 1)
        lab[:, :, 1:] = 128 + 1.32 * (lab[:, :, 1:] - 128)
        lab = _byte(lab)
    else:
        raise ValueError(method)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def prepare(base, args, method):
    # Reserve a fresh path: a second run must never rebuild an active dataset.
    output = args.prepared_root.resolve() / args.name
    for source in (args.data_root.resolve(), (base.ROOT / "datasets").resolve()):
        if output.is_relative_to(source):
            raise ValueError(f"Refusing to write under {source}")
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)

    def render(pair):
        src, dst = pair
        image = cv2.imread(str(src))
        if image is None:
            raise ValueError(f"Unreadable image: {src}")
        if not cv2.imwrite(str(dst), filter_frame(image, method)):
            raise OSError(f"Failed to write {dst}")

    # Render once per frame before the base script checks paths and writes data.yaml.
    pairs = []
    total = len(base.collect_images(args.data_root))

    def enqueue(src, dst):
        pairs.append((src, dst))
        if len(pairs) == total:
            with ThreadPoolExecutor(max_workers=4) as pool:
                for i, _ in enumerate(pool.map(render, pairs), 1):
                    if i % 500 == 0 or i == total:
                        print(f"{method}: {i}/{total}", flush=True)

    return base.prepare_dataset(args.data_root, output, args.val_ratio, args.seed,
                                write_image=enqueue)


def run(base, method):
    args = base.parse_args(filtered=True)
    seg = hasattr(args, "copy_paste")
    models = ("yolo26n-seg", "yolo26s-seg") if seg else ("yolo11n", "yolo11s", "yolo26n", "yolo26s")
    if args.list_models:
        print(*models, sep="\n")
        return
    model = args.model.removesuffix(".yaml")
    if model not in models:
        raise SystemExit(f"Choose a scratch architecture: {models}")
    if args.name == "exp":
        args.name = f"{model}_guided_{method}"
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        raise ValueError("Expected a single experiment name")
    if not args.prepare_only and (args.project / args.name).exists():
        raise FileExistsError("Choose a fresh --name for scratch training")
    data = prepare(base, args, method)
    if args.prepare_only:
        return
    from ultralytics import YOLO

    net = YOLO(f"{model}.yaml")
    base.attach_log_callbacks(net, args.logs_dir / args.name)
    options = vars(args).copy()
    for key in ("model", "models_dir", "data_root", "prepared_root", "val_ratio",
                "logs_dir", "prepare_only", "list_models"):
        options.pop(key)
    options["project"] = str(args.project)
    net.train(data=str(data), pretrained=False, resume=False, plots=True, **options)
