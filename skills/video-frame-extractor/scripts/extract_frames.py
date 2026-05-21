#!/usr/bin/env python3
"""
Video Frame Extractor — extract frames from videos in a directory tree.

Samples 1 frame every N frames (default: 100), saves each video's frames
under the output directory while preserving the source folder tree by default.

Usage:
    python3 extract_frames.py /path/to/videos
    python3 extract_frames.py /path/to/videos --step 100 --output images
    python3 extract_frames.py /path/to/videos --ext .mp4 .avi .mov --workers 4
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Union

# ── config defaults ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = PROJECT_ROOT / "images"
DEFAULT_STEP   = 100
VIDEO_EXTS     = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v", ".ts", ".3gp"}
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "default_config.yaml"


def _parse_scalar(value: str):
    value = value.strip()
    if value.lower() in {"null", "none", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def load_yaml_config(path: Union[str, Path]) -> dict:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        return {}

    result = {}
    current_key = None
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and ":" in stripped:
            key, value = stripped.split(":", 1)
            current_key = key.strip()
            value = value.strip()
            result[current_key] = _parse_scalar(value) if value else []
            continue
        if current_key and stripped.startswith("- "):
            if not isinstance(result.get(current_key), list):
                result[current_key] = []
            result[current_key].append(_parse_scalar(stripped[2:]))
    return result


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def find_videos(root: str, extensions: set) -> List[Path]:
    """Walk *root* recursively and return every video file path."""
    videos = []
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix.lower() in extensions:
                videos.append(p)
    return sorted(videos)


def _ffprobe_fps(path: Path) -> float:
    """Return frame-rate via ffprobe, or 0 on failure."""
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=r_frame_rate",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, timeout=30,
        )
        out = r.stdout.strip()
        if "/" in out:
            num, den = out.split("/")
            return float(num) / float(den)
        return float(out) if out else 0.0
    except Exception:
        return 0.0


def extract_with_ffmpeg(video_path: Path, out_dir: Path, step: int, fps: float) -> int:
    """
    Extract using ffmpeg's select filter (fast, no Python decode overhead).
    Returns number of frames written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # If we have fps, compute the select expression as time-based → more reliable.
    if fps > 0:
        interval = step / fps  # seconds between extractions
        select_expr = f"not(mod(n\\,{step}))"
    else:
        select_expr = f"not(mod(n\\,{step}))"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"select='{select_expr}'",
        "-vsync", "vfr",
        "-q:v", "2",
        "-frame_pts", "1",
        f"{out_dir}/%06d.jpg",
    ]
    try:
        subprocess.run(cmd, check=True, timeout=600)
    except subprocess.CalledProcessError:
        # Try again with a simpler approach — force fps filter
        camera_fps = fps if fps > 0 else 30.0
        interval = step / camera_fps
        cmd2 = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", f"fps=fps=1/{interval}",
            "-q:v", "2",
            f"{out_dir}/%06d.jpg",
        ]
        subprocess.run(cmd2, check=True, timeout=600)

    # Count jpg files written
    count = len(list(out_dir.glob("*.jpg")))
    return count


def extract_with_opencv(video_path: Path, out_dir: Path, step: int) -> int:
    """
    Fallback using OpenCV — reads every frame, writes one every *step*.
    """
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[WARN] Cannot open: {video_path}", file=sys.stderr)
        return 0

    frame_idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            out_path = out_dir / f"{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved += 1
        frame_idx += 1

    cap.release()
    return saved


def output_dir_for_video(
    video_path: Path,
    source_root: Path,
    output_root: Path,
    preserve_structure: bool,
) -> Path:
    """Return the output folder for one video's extracted frames."""
    if preserve_structure:
        try:
            relative_parent = video_path.resolve().parent.relative_to(source_root.resolve())
        except ValueError:
            relative_parent = Path()
        return output_root / relative_parent / video_path.stem
    return output_root / video_path.stem


def process_one(
    video_path: Path,
    step: int,
    output_root: Path,
    source_root: Path,
    preserve_structure: bool,
) -> tuple:
    """Extract frames for a single video. Returns (name, count, ok)."""
    out_dir = output_dir_for_video(video_path, source_root, output_root, preserve_structure)

    # Prefer ffmpeg, fallback to OpenCV
    fps = _ffprobe_fps(video_path)
    try:
        if sys.version_info >= (3, 0):
            count = extract_with_ffmpeg(video_path, out_dir, step, fps)
            return (str(video_path), count, True)
    except Exception:
        pass

    try:
        count = extract_with_opencv(video_path, out_dir, step)
        return (str(video_path), count, True)
    except Exception as e:
        return (str(video_path), 0, False)


def main():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Skill default YAML config.")
    bootstrap_args, _ = bootstrap.parse_known_args()
    config = load_yaml_config(bootstrap_args.config)

    parser = argparse.ArgumentParser(
        description="Extract frames from videos recursively",
        parents=[bootstrap],
    )
    parser.add_argument("source", nargs="?", default=config.get("source"), help="Source directory containing videos")
    parser.add_argument("--step", type=int, default=int(config.get("step") or DEFAULT_STEP), help="Sample 1 frame every N frames")
    parser.add_argument("--output", default=config.get("output") or DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--ext", nargs="+", default=None, help="Override video extensions")
    parser.add_argument("--workers", type=int, default=int(config.get("workers") or 1), help="Parallel workers")
    parser.add_argument(
        "--preserve-structure",
        dest="preserve_structure",
        action="store_true",
        default=bool(config.get("preserve_structure", True)),
        help="Preserve each video's relative source directory under the output root.",
    )
    parser.add_argument(
        "--flat-output",
        dest="preserve_structure",
        action="store_false",
        help="Disable source directory preservation and write one folder per video stem directly under output.",
    )
    args = parser.parse_args()

    if not args.source:
        parser.error("source is required, either as an argument or in default_config.yaml")

    src = resolve_project_path(args.source).resolve()
    if not src.is_dir():
        print(f"[ERROR] Not a directory: {src}", file=sys.stderr)
        sys.exit(1)

    configured_exts = config.get("extensions") if isinstance(config.get("extensions"), list) else None
    exts = set(configured_exts or VIDEO_EXTS)
    if args.ext:
        exts |= {e if e.startswith(".") else f".{e}" for e in args.ext}

    videos = find_videos(str(src), exts)
    if not videos:
        print(f"[INFO] No video files found under {src}")
        return

    layout = "preserving source directory structure" if args.preserve_structure else "flat output"
    print(f"Found {len(videos)} video(s), extracting 1 frame every {args.step} frames ({layout})…")
    output_root = resolve_project_path(args.output)

    ok, fail = 0, 0
    total_frames = 0

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(process_one, v, args.step, output_root, src, args.preserve_structure): v
                for v in videos
            }
            for fut in as_completed(futures):
                name, count, status = fut.result()
                if status:
                    print(f"  [OK] {Path(name).name} → {count} frames")
                    ok += 1
                    total_frames += count
                else:
                    print(f"  [FAIL] {Path(name).name}", file=sys.stderr)
                    fail += 1
    else:
        for v in videos:
            name, count, status = process_one(v, args.step, output_root, src, args.preserve_structure)
            if status:
                print(f"  [OK] {Path(v).name} → {count} frames")
                ok += 1
                total_frames += count
            else:
                print(f"  [FAIL] {Path(v).name}", file=sys.stderr)
                fail += 1

    print(f"\nDone — {ok} succeeded, {fail} failed, {total_frames} frames total → {output_root}")


if __name__ == "__main__":
    main()
