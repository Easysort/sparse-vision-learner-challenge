#!/usr/bin/env python3
"""Generate a Chinese PDF comparing 2026-12-31 and 2027-01-01 YOLO training curves."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

ROOT = Path("/media/kouge/0E4409400E440940/sparse-vision-learner-challenge")
CSV_PREV = ROOT / "outputs" / "metrics_2026.12.31"
CSV_NOW = ROOT / "outputs" / "metrics_2027.01.01"
OUT_PDF = ROOT / "outputs" / "six_model_train_curves_2027.01.01.pdf"
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_MED = "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

MODELS = [
    {"id": "yolo26n", "label": "yolo26n", "csv": "yolo26n.csv", "color": "#1f4e79", "task": "detect"},
    {"id": "yolo26s", "label": "yolo26s", "csv": "yolo26s.csv", "color": "#c45911", "task": "detect"},
    {"id": "yolo11n", "label": "yolo11n", "csv": "yolo11n.csv", "color": "#2e7d32", "task": "detect"},
    {"id": "yolo11s", "label": "yolo11s", "csv": "yolo11s.csv", "color": "#b71c1c", "task": "detect"},
    {"id": "yolo26n-seg", "label": "yolo26n-seg", "csv": "yolo26n_seg.csv", "color": "#6a1b9a", "task": "segment"},
    {"id": "yolo26s-seg", "label": "yolo26s-seg", "csv": "yolo26s_seg.csv", "color": "#00838f", "task": "segment"},
]

NOW_STATUS = {
    "yolo26n": "已早停",
    "yolo26s": "已早停",
    "yolo11n": "已早停",
    "yolo11s": "训练中",
    "yolo26n-seg": "训练中",
    "yolo26s-seg": "训练中",
}

PREV_STATUS = {
    "yolo26n": "已早停",
    "yolo26s": "已早停",
    "yolo11n": "已早停",
    "yolo11s": "已早停",
    "yolo26n-seg": "已早停",
    "yolo26s-seg": "已早停",
}

METRICS = [
    ("train/box_loss", "Train box loss", "Loss", False),
    ("train/cls_loss", "Train cls loss", "Loss", False),
    ("metrics/precision(B)", "Precision", "Precision", True),
    ("metrics/recall(B)", "Recall", "Recall", True),
    ("metrics/mAP50(B)", "mAP50", "mAP50", True),
    ("metrics/mAP50-95(B)", "mAP50-95", "mAP50-95", True),
]


def fp(path: str, size: float) -> font_manager.FontProperties:
    return font_manager.FontProperties(fname=path, size=size)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def series(rows: list[dict[str, str]], key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for row in rows:
        xs.append(int(float(row["epoch"])))
        ys.append(float(row[key]))
    return xs, ys


def best_row(rows: list[dict[str, str]], key: str) -> dict[str, str]:
    return max(rows, key=lambda r: float(r[key]))


def fmt(n: float, d: int = 3) -> str:
    return f"{n:.{d}f}"


def signed(n: float, d: int = 3) -> str:
    return f"{n:+.{d}f}"


def add_header(fig, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.955, title, fontproperties=fp(FONT_BOLD, 16), color="#1a1a1a")
    fig.text(0.06, 0.928, subtitle, fontproperties=fp(FONT_REG, 9), color="#555555")
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.918, 0.918], color="#cccccc", lw=0.8, transform=fig.transFigure))


def add_footer(fig, page: int, total: int, source: str) -> None:
    fig.text(0.06, 0.028, source, fontproperties=fp(FONT_REG, 7.5), color="#666666")
    fig.text(0.94, 0.028, f"{page} / {total}", fontproperties=fp(FONT_REG, 8), color="#666666", ha="right")


def draw_table(fig, headers, col_x, rows, top, row_h=0.032, highlight=None) -> None:
    n_rows = len(rows)
    fig.add_artist(
        FancyBboxPatch(
            (0.05, top - row_h * (n_rows + 1.15)),
            0.90,
            row_h * (n_rows + 1.35),
            boxstyle="square,pad=0",
            linewidth=0.6,
            edgecolor="#d0d0d0",
            facecolor="#f7f7f7",
            transform=fig.transFigure,
            mutation_aspect=0.4,
        )
    )
    for x, h in zip(col_x, headers):
        fig.text(x, top, h, fontproperties=fp(FONT_BOLD, 8.2), color="#222222")
    fig.add_artist(
        plt.Line2D([0.06, 0.94], [top - 0.010, top - 0.010], color="#bbbbbb", lw=0.7, transform=fig.transFigure)
    )
    highlight = highlight or set()
    for i, vals in enumerate(rows):
        yy = top - row_h * (i + 1)
        weight = FONT_MED if vals[0] in highlight else FONT_REG
        for x, v in zip(col_x, vals):
            fig.text(x, yy, v, fontproperties=fp(weight, 8.1), color="#111111")


def load_run(csv_dir: Path, status_map: dict[str, str]) -> list[dict]:
    data = []
    for spec in MODELS:
        rows = load_csv(csv_dir / spec["csv"])
        item = dict(spec)
        item["rows"] = rows
        item["epochs"] = len(rows)
        item["status"] = status_map[spec["id"]]
        item["best95"] = best_row(rows, "metrics/mAP50-95(B)")
        item["best50"] = best_row(rows, "metrics/mAP50(B)")
        item["last"] = rows[-1]
        if spec["task"] == "segment":
            item["best_mask95"] = best_row(rows, "metrics/mAP50-95(M)")
        data.append(item)
    return data


def page_cover(pdf: PdfPages, now: list[dict], prev: list[dict], total: int) -> None:
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    add_header(
        fig,
        "六个模型训练结果对比",
        "本次负样本增强训练  ·  对照 models_2026.12.31  ·  内部验证集  ·  2027-01-01",
    )

    notes = [
        "共同配置：imgsz 1280，目标 400 轮，早停 patience=50，degrees=15。本次从 COCO 预训练权重重新训练。",
        "官方评分按框 IoU。表中 Precision / Recall / mAP 均为框指标。最好轮次按内部验证集框 mAP50-95 选取。",
        "两次训练的内部验证划分来自不同数据集，数字可对照，但不能当成同一验证集上的严格复现。",
        "yolo11s、yolo26n-seg、yolo26s-seg 仍在训练，表中是当前最好轮次，不是最终结果。",
    ]
    y = 0.890
    for line in notes:
        fig.text(0.06, y, line, fontproperties=fp(FONT_REG, 8.4), color="#333333")
        y -= 0.022

    headers = ["模型", "状态", "轮数", "最好轮次", "Precision", "Recall", "mAP50", "mAP50-95"]
    col_x = [0.06, 0.20, 0.30, 0.39, 0.51, 0.62, 0.73, 0.84]
    best_map = max(float(m["best95"]["metrics/mAP50-95(B)"]) for m in now)
    best_ids = {m["label"] for m in now if abs(float(m["best95"]["metrics/mAP50-95(B)"]) - best_map) < 1e-9}
    rows = []
    for m in now:
        r = m["best95"]
        rows.append(
            [
                m["label"],
                m["status"],
                str(m["epochs"]),
                str(int(float(r["epoch"]))),
                fmt(float(r["metrics/precision(B)"])),
                fmt(float(r["metrics/recall(B)"])),
                fmt(float(r["metrics/mAP50(B)"])),
                fmt(float(r["metrics/mAP50-95(B)"])),
            ]
        )
    draw_table(fig, headers, col_x, rows, top=0.790, highlight=best_ids)

    fig.text(
        0.06,
        0.548,
        f"本次当前最高框 mAP50-95 为 {'、'.join(sorted(best_ids))} 的 {fmt(best_map)}。",
        fontproperties=fp(FONT_REG, 8.6),
        color="#444444",
    )

    fig.text(0.06, 0.518, "与 2026-12-31 对照", fontproperties=fp(FONT_BOLD, 11), color="#1a1a1a")
    cmp_headers = ["模型", "上次 mAP50-95", "本次 mAP50-95", "差值", "上次 Recall", "本次 Recall", "上次 cls", "本次 cls"]
    cmp_x = [0.06, 0.18, 0.32, 0.46, 0.54, 0.66, 0.78, 0.87]
    prev_by_id = {m["id"]: m for m in prev}
    cmp_rows = []
    for m in now:
        p = prev_by_id[m["id"]]
        now_map = float(m["best95"]["metrics/mAP50-95(B)"])
        prev_map = float(p["best95"]["metrics/mAP50-95(B)"])
        cmp_rows.append(
            [
                m["label"],
                fmt(prev_map),
                fmt(now_map),
                signed(now_map - prev_map),
                fmt(float(p["best95"]["metrics/recall(B)"])),
                fmt(float(m["best95"]["metrics/recall(B)"])),
                fmt(float(p["best95"]["train/cls_loss"])),
                fmt(float(m["best95"]["train/cls_loss"])),
            ]
        )
    draw_table(fig, cmp_headers, cmp_x, cmp_rows, top=0.488, row_h=0.028)

    fig.text(0.06, 0.268, "最好轮次训练损失", fontproperties=fp(FONT_BOLD, 11), color="#1a1a1a")
    loss_headers = ["模型", "本次 box loss", "本次 cls loss", "上次 box loss", "上次 cls loss", "本次最后一轮", "上次最后一轮"]
    loss_x = [0.06, 0.20, 0.34, 0.48, 0.62, 0.76, 0.87]
    loss_rows = []
    for m in now:
        p = prev_by_id[m["id"]]
        loss_rows.append(
            [
                m["label"],
                fmt(float(m["best95"]["train/box_loss"])),
                fmt(float(m["best95"]["train/cls_loss"])),
                fmt(float(p["best95"]["train/box_loss"])),
                fmt(float(p["best95"]["train/cls_loss"])),
                str(m["epochs"]),
                str(p["epochs"]),
            ]
        )
    draw_table(fig, loss_headers, loss_x, loss_rows, top=0.240, row_h=0.026)

    add_footer(
        fig,
        1,
        total,
        "来源：4090-server 内部验证 results.csv  ·  未使用官方 val.mp4  ·  上次权重 models/models_2026.12.31",
    )
    pdf.savefig(fig)
    plt.close(fig)


def page_charts(
    pdf: PdfPages,
    data: list[dict],
    metrics: list[tuple],
    page: int,
    total: int,
    title: str,
    subtitle: str,
    source: str,
    mark_best_key: str | None = "metrics/mAP50-95(B)",
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.08, right=0.96, top=0.86, bottom=0.10, hspace=0.32)
    add_header(fig, title, subtitle)

    for ax, (key, metric_title, ylabel, unit_interval) in zip(axes, metrics):
        for m in data:
            xs, ys = series(m["rows"], key)
            ax.plot(xs, ys, color=m["color"], lw=1.6, label=m["label"])
            if mark_best_key and key == mark_best_key:
                best = best_row(m["rows"], key)
                ax.scatter(
                    [int(float(best["epoch"]))],
                    [float(best[key])],
                    color=m["color"],
                    s=18,
                    zorder=3,
                )
        ax.set_title(metric_title, fontproperties=fp(FONT_BOLD, 12), loc="left", pad=8)
        ax.set_xlabel("Epoch", fontproperties=fp(FONT_REG, 9))
        ax.set_ylabel(ylabel, fontproperties=fp(FONT_REG, 9))
        ax.grid(True, color="#e6e6e6", lw=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if unit_interval:
            ax.set_ylim(0.0, 1.02)
        ax.legend(
            prop=fp(FONT_REG, 8),
            frameon=False,
            ncol=3,
            loc="lower right" if unit_interval else "upper right",
        )
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(fp(FONT_REG, 8))

    add_footer(fig, page, total, source)
    pdf.savefig(fig)
    plt.close(fig)


def page_overlay(pdf: PdfPages, now: list[dict], prev: list[dict], page: int, total: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11.69, 8.27))
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.10, hspace=0.38, wspace=0.28)
    add_header(fig, "框 mAP50-95 对照曲线", "实线为本次训练，虚线为 2026-12-31。圆点标出各自最好轮次。")
    prev_by_id = {m["id"]: m for m in prev}
    for ax, m in zip(axes.ravel(), now):
        p = prev_by_id[m["id"]]
        xs, ys = series(m["rows"], "metrics/mAP50-95(B)")
        px, py = series(p["rows"], "metrics/mAP50-95(B)")
        ax.plot(xs, ys, color=m["color"], lw=1.6, label="本次")
        ax.plot(px, py, color=m["color"], lw=1.3, ls="--", label="12.31")
        best = m["best95"]
        pbest = p["best95"]
        ax.scatter([int(float(best["epoch"]))], [float(best["metrics/mAP50-95(B)"])], color=m["color"], s=16, zorder=3)
        ax.scatter(
            [int(float(pbest["epoch"]))],
            [float(pbest["metrics/mAP50-95(B)"])],
            color=m["color"],
            s=16,
            marker="x",
            zorder=3,
        )
        ax.set_title(m["label"], fontproperties=fp(FONT_BOLD, 10), loc="left")
        ax.set_xlabel("Epoch", fontproperties=fp(FONT_REG, 8))
        ax.set_ylabel("mAP50-95", fontproperties=fp(FONT_REG, 8))
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, color="#e6e6e6", lw=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(prop=fp(FONT_REG, 7), frameon=False, loc="lower right")
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontproperties(fp(FONT_REG, 7))
    add_footer(
        fig,
        page,
        total,
        "来源：4090-server 内部验证 results.csv  ·  两次数据集不同，曲线只作对照",
    )
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    now = load_run(CSV_NOW, NOW_STATUS)
    prev = load_run(CSV_PREV, PREV_STATUS)
    total = 8
    src_now = "来源：4090-server 本次 neg_e400 内部验证 results.csv  ·  imgsz=1280  ·  未使用官方 val.mp4"
    src_prev = "来源：4090-server 上次 rev_e400 / models_2026.12.31 内部验证 results.csv  ·  未使用官方 val.mp4"
    with PdfPages(OUT_PDF) as pdf:
        page_cover(pdf, now, prev, total)
        page_charts(pdf, now, METRICS[0:2], 2, total, "本次训练损失曲线", "Train box loss 与 Train cls loss。", src_now, None)
        page_charts(pdf, now, METRICS[2:4], 3, total, "本次 Precision 与 Recall 曲线", "内部验证集框指标。", src_now, None)
        page_charts(pdf, now, METRICS[4:6], 4, total, "本次 mAP50 与 mAP50-95 曲线", "内部验证集框指标。", src_now)
        page_charts(pdf, prev, METRICS[0:2], 5, total, "2026-12-31 训练损失曲线", "对应 models/models_2026.12.31。", src_prev, None)
        page_charts(pdf, prev, METRICS[2:4], 6, total, "2026-12-31 Precision 与 Recall 曲线", "对应 models/models_2026.12.31。", src_prev, None)
        page_charts(pdf, prev, METRICS[4:6], 7, total, "2026-12-31 mAP50 与 mAP50-95 曲线", "对应 models/models_2026.12.31。", src_prev)
        page_overlay(pdf, now, prev, 8, total)
        info = pdf.infodict()
        info["Title"] = "六个模型训练结果对比 2027-01-01"
        info["Author"] = "sparse-vision-learner-challenge"
        info["Subject"] = "YOLO training curves current vs 2026-12-31"

    print(f"wrote {OUT_PDF} size={OUT_PDF.stat().st_size}")
    print("NOW")
    for m in now:
        b = m["best95"]
        print(
            f"{m['label']}: status={m['status']} epochs={m['epochs']} best95@{int(float(b['epoch']))} "
            f"P={float(b['metrics/precision(B)']):.4f} R={float(b['metrics/recall(B)']):.4f} "
            f"mAP50={float(b['metrics/mAP50(B)']):.4f} mAP95={float(b['metrics/mAP50-95(B)']):.4f} "
            f"box={float(b['train/box_loss']):.4f} cls={float(b['train/cls_loss']):.4f}"
        )
    print("PREV")
    for m in prev:
        b = m["best95"]
        print(
            f"{m['label']}: epochs={m['epochs']} best95@{int(float(b['epoch']))} "
            f"P={float(b['metrics/precision(B)']):.4f} R={float(b['metrics/recall(B)']):.4f} "
            f"mAP50={float(b['metrics/mAP50(B)']):.4f} mAP95={float(b['metrics/mAP50-95(B)']):.4f} "
            f"box={float(b['train/box_loss']):.4f} cls={float(b['train/cls_loss']):.4f}"
        )


if __name__ == "__main__":
    main()
