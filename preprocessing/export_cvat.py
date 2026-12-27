#!/usr/bin/env python3
"""Export SAM2 tracks to CVAT for video 1.1 XML, review lists, and preview frames."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import cv2

ROOT = Path(__file__).resolve().parent
COLORS = {
    "metal": (0, 165, 255),
    "plastic": (80, 220, 80),
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export finished tracks to CVAT video 1.1.")
    ap.add_argument("--videos", nargs="+", default=["belt_01", "belt_02", "belt_03", "belt_04"])
    ap.add_argument("--tracks-dir", type=Path, default=ROOT / "tracks")
    ap.add_argument("--frames-dir", type=Path, default=ROOT / "frames")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    ap.add_argument("--preview-per-video", type=int, default=6)
    ap.add_argument("--short-track-frames", type=int, default=2)
    ap.add_argument("--low-score", type=float, default=0.65)
    ap.add_argument("--loose-box-ratio", type=float, default=4.0)
    return ap.parse_args()


def frame_size(frames_dir: Path) -> tuple[int, int, int]:
    paths = sorted(frames_dir.glob("*.jpg"))
    if not paths:
        raise FileNotFoundError(f"No frames in {frames_dir}")
    image = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read {paths[0]}")
    height, width = image.shape[:2]
    return width, height, len(paths)


def xywh_to_xyxy(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in bbox]
    xtl = min(max(x, 0.0), width - 1.0)
    ytl = min(max(y, 0.0), height - 1.0)
    xbr = min(max(x + w, xtl + 1.0), float(width))
    ybr = min(max(y + h, ytl + 1.0), float(height))
    return xtl, ytl, xbr, ybr


def box_xml(frame: int, bbox: list[float], width: int, height: int, outside: int) -> str:
    xtl, ytl, xbr, ybr = xywh_to_xyxy(bbox, width, height)
    return (
        f'    <box frame="{frame}" xtl="{xtl:.2f}" ytl="{ytl:.2f}" '
        f'xbr="{xbr:.2f}" ybr="{ybr:.2f}" outside="{outside}" '
        f'occluded="0" keyframe="1" z_order="0"></box>'
    )


def track_segments(frames: list[dict]) -> list[list[dict]]:
    ordered = sorted(frames, key=lambda item: int(item["frame_index"]))
    if not ordered:
        return []
    segments = [[ordered[0]]]
    for item in ordered[1:]:
        if int(item["frame_index"]) == int(segments[-1][-1]["frame_index"]) + 1:
            segments[-1].append(item)
        else:
            segments.append([item])
    return segments


def uncertain_reasons(track: dict, args: argparse.Namespace) -> list[str]:
    reasons = []
    if int(track["num_frames"]) <= args.short_track_frames:
        reasons.append("short_track")
    if float(track["score"]) < args.low_score:
        reasons.append("low_score")
    frames = track["frames"]
    indices = [int(item["frame_index"]) for item in frames]
    if indices and indices[-1] - indices[0] + 1 != len(indices):
        reasons.append("frame_gap")
    for item in frames:
        x, y, w, h = [float(v) for v in item["bbox"]]
        box_area = max(w, 0.0) * max(h, 0.0)
        mask_area = float(item.get("area", 0.0))
        if mask_area > 0 and box_area / mask_area >= args.loose_box_ratio:
            reasons.append("loose_box")
            break
        if w >= 300 or h >= 200:
            reasons.append("large_box")
            break
    return reasons


def write_cvat_xml(
    video_name: str,
    tracks: list[dict],
    width: int,
    height: int,
    num_frames: int,
    out_path: Path,
) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f+00:00")
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<annotations>",
        "  <version>1.1</version>",
        "  <meta>",
        "    <task>",
        f"      <name>{escape(video_name)}</name>",
        f"      <size>{num_frames}</size>",
        "      <mode>interpolation</mode>",
        "      <overlap>0</overlap>",
        "      <start_frame>0</start_frame>",
        f"      <stop_frame>{num_frames - 1}</stop_frame>",
        f"      <created>{now}</created>",
        f"      <updated>{now}</updated>",
        "      <labels>",
        "        <label><name>metal</name><attributes></attributes></label>",
        "        <label><name>plastic</name><attributes></attributes></label>",
        "      </labels>",
        "      <segments>",
        "        <segment>",
        "          <id>0</id>",
        "          <start>0</start>",
        f"          <stop>{num_frames - 1}</stop>",
        "        </segment>",
        "      </segments>",
        "      <original_size>",
        f"        <width>{width}</width>",
        f"        <height>{height}</height>",
        "      </original_size>",
        "    </task>",
        f"    <dumped>{now}</dumped>",
        "  </meta>",
    ]
    for track in tracks:
        label = track["class"]
        if label not in {"metal", "plastic"}:
            continue
        lines.append(
            f'  <track id="{int(track["track_id"])}" label="{label}" source="auto">'
        )
        for segment in track_segments(track["frames"]):
            for item in segment:
                lines.append(
                    box_xml(int(item["frame_index"]), item["bbox"], width, height, outside=0)
                )
            last = segment[-1]
            end_frame = int(last["frame_index"]) + 1
            if end_frame < num_frames:
                lines.append(box_xml(end_frame, last["bbox"], width, height, outside=1))
        lines.append("  </track>")
    lines.append("</annotations>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def draw_preview(frame_bgr: np.ndarray, items: list[dict]) -> np.ndarray:
    canvas = frame_bgr.copy()
    for item in items:
        x, y, w, h = [int(round(v)) for v in item["bbox"]]
        color = COLORS.get(item["class"], (255, 255, 255))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        tag = f'{item["class"][0]}{item["track_id"]}'
        cv2.putText(
            canvas,
            tag,
            (x, max(16, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def export_video(video_name: str, args: argparse.Namespace) -> dict | None:
    tracks_path = args.tracks_dir / video_name / "tracks.json"
    if not tracks_path.exists():
        print(f"{video_name}: skip, missing {tracks_path}", flush=True)
        return None
    tracks = json.loads(tracks_path.read_text())
    width, height, num_frames = frame_size(args.frames_dir / video_name)
    cvat_dir = args.out_dir / "cvat"
    preview_dir = args.out_dir / "preview" / video_name
    cvat_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    xml_path = cvat_dir / f"{video_name}.xml"
    write_cvat_xml(video_name, tracks, width, height, num_frames, xml_path)

    boxes_by_frame: dict[int, list[dict]] = defaultdict(list)
    uncertain = []
    for track in tracks:
        reasons = uncertain_reasons(track, args)
        if reasons:
            uncertain.append(
                {
                    "video": video_name,
                    "track_id": track["track_id"],
                    "class": track["class"],
                    "score": track["score"],
                    "num_frames": track["num_frames"],
                    "reasons": reasons,
                    "frames": [int(item["frame_index"]) for item in track["frames"]],
                }
            )
        for item in track["frames"]:
            boxes_by_frame[int(item["frame_index"])].append(
                {
                    "track_id": track["track_id"],
                    "class": track["class"],
                    "bbox": item["bbox"],
                    "score": track["score"],
                }
            )

    ranked = sorted(boxes_by_frame, key=lambda idx: (-len(boxes_by_frame[idx]), idx))
    preview_frames = ranked[: args.preview_per_video]
    if 0 not in preview_frames:
        preview_frames.append(0)
    preview_paths = []
    for frame_idx in preview_frames:
        frame_path = args.frames_dir / video_name / f"{frame_idx:06d}.jpg"
        frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        drawn = draw_preview(frame, boxes_by_frame.get(frame_idx, []))
        out_path = preview_dir / f"f{frame_idx:06d}.jpg"
        cv2.imwrite(str(out_path), drawn, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        preview_paths.append(str(out_path.relative_to(args.out_dir)))

    summary = {
        "video": video_name,
        "frames": num_frames,
        "width": width,
        "height": height,
        "tracks": len(tracks),
        "boxes": sum(len(track["frames"]) for track in tracks),
        "uncertain_tracks": len(uncertain),
        "xml": str(xml_path.relative_to(args.out_dir)),
        "previews": preview_paths,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return {"summary": summary, "uncertain": uncertain}


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    uncertain = []
    for video_name in args.videos:
        result = export_video(video_name, args)
        if result is None:
            continue
        summaries.append(result["summary"])
        uncertain.extend(result["uncertain"])
    review_dir = args.out_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    (review_dir / "uncertain_tracks.json").write_text(json.dumps(uncertain, indent=2) + "\n")
    (args.out_dir / "export_summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"wrote {len(summaries)} videos, {len(uncertain)} uncertain tracks", flush=True)


if __name__ == "__main__":
    main()
