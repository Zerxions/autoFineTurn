from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Union


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FRAMES_OUTPUT = PROJECT_ROOT / "images"
EXTRACT_SCRIPT = PROJECT_ROOT / "skills" / "video-frame-extractor" / "scripts" / "extract_frames.py"
PRELABEL_SCRIPT = PROJECT_ROOT / "skills" / "auto-prelabel-openclaw" / "scripts" / "prelabel_pipeline.py"
REVIEW_EXPORT_SCRIPT = PROJECT_ROOT / "skills" / "x-anylabeling-auto-yolo" / "scripts" / "review_and_export_yolo.py"
DEFAULT_ONNX_CONFIG = PROJECT_ROOT / "autoLabel" / "configs" / "onnx_inference.yaml"
DEFAULT_SAM3_CHECKPOINT = PROJECT_ROOT / "autoLabel" / "sam3" / "models" / "sam3.pt"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "default_config.yaml"


def _parse_scalar(value: str):
    value = value.strip()
    if value in {"[]", "{}"}:
        return [] if value == "[]" else {}
    if value.lower() in {"null", "none", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith("["):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def convert_json_to_yolo_txt(frames_dir: Path, class_names: list) -> int:
    """Convert LabelMe-style JSON annotations to YOLO .txt format.
    Returns number of bounding boxes converted."""
    total = 0
    for json_path in sorted(frames_dir.rglob("*.json")):
        with open(json_path) as f:
            data = json.load(f)
        img_w, img_h = data.get("imageWidth", 1920), data.get("imageHeight", 1080)
        txt_path = json_path.with_suffix(".txt")
        lines = []
        for shape in data.get("shapes", []):
            label = shape["label"]
            if label not in class_names:
                continue
            class_id = class_names.index(label)
            pts = shape["points"]
            if shape.get("shape_type") == "rectangle":
                x1, y1 = pts[0]
                x2, y2 = pts[2]
            else:
                xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
            total += 1
        with open(txt_path, 'w') as f:
            if lines:
                f.write("\n".join(lines) + "\n")
    return total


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


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Skill default YAML config.")
    bootstrap_args, _ = bootstrap.parse_known_args()
    config = load_yaml_config(bootstrap_args.config)

    parser = argparse.ArgumentParser(
        description=(
            "Full video-to-prelabel workflow: extract video frames, run ONNX+SAM3 "
            "JSON pre-labeling, open X-AnyLabeling for review, and export YOLO labels on close."
        ),
        parents=[bootstrap],
    )
    parser.add_argument("--videos", default=config.get("videos"), help="Video folder to scan recursively.")
    parser.add_argument("--frames-output", default=config.get("frames_output") or str(DEFAULT_FRAMES_OUTPUT), help="Root folder for extracted frames.")
    parser.add_argument("--frame-step", type=int, default=int(config.get("frame_step") or 100), help="Extract one frame every N frames.")
    parser.add_argument("--frame-workers", type=int, default=int(config.get("frame_workers") or 1), help="Parallel workers for frame extraction.")
    parser.add_argument(
        "--preserve-video-structure",
        dest="preserve_video_structure",
        action="store_true",
        default=bool(config.get("preserve_video_structure", True)),
        help="Preserve the source video folder tree under --frames-output.",
    )
    parser.add_argument(
        "--flat-frame-output",
        dest="preserve_video_structure",
        action="store_false",
        help="Write extracted video folders directly under --frames-output, without source subdirectories.",
    )
    parser.add_argument("--skip-extract", action="store_true", default=bool(config.get("skip_extract", False)), help="Use existing frames under --frames-output.")
    parser.add_argument("--skip-review", action="store_true", default=bool(config.get("skip_review", False)), help="Stop after JSON pre-labeling; do not open X-AnyLabeling or export YOLO.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without running them.")

    parser.add_argument("--python", default=config.get("python") or sys.executable, help="Python executable for all child scripts.")
    parser.add_argument("--onnx-config", default=config.get("onnx_config") or str(DEFAULT_ONNX_CONFIG))
    parser.add_argument("--onnx-model-path", default=config.get("onnx_model_path"))
    parser.add_argument("--model-name", choices=["yolo12", "yolo26"], default=config.get("model_name"))
    parser.add_argument("--image-width", type=int, default=config.get("image_width"))
    parser.add_argument("--image-height", type=int, default=config.get("image_height"))
    parser.add_argument("--classes", default=config.get("classes"), help="Comma list or classes file; reused for pre-labeling and YOLO export.")
    parser.add_argument("--score-threshold", type=float, default=config.get("score_threshold"))
    parser.add_argument("--iou-threshold", type=float, default=config.get("iou_threshold"))
    parser.add_argument("--sam3-checkpoint", default=config.get("sam3_checkpoint") or str(DEFAULT_SAM3_CHECKPOINT))
    parser.add_argument("--device", default=config.get("device"), help="cuda, cpu, or empty for auto.")
    parser.add_argument("--sam3-confidence-threshold", type=float, default=config.get("sam3_confidence_threshold"))
    parser.add_argument("--template-top-k-per-class", type=int, default=config.get("template_top_k_per_class"))
    parser.add_argument("--template-match-threshold", type=float, default=config.get("template_match_threshold"))
    parser.add_argument("--fusion-iou-threshold", type=float, default=config.get("fusion_iou_threshold"))

    parser.add_argument("--yolo-mode", default=config.get("yolo_mode") or "detect", choices=["detect", "segment", "obb", "pose"])
    parser.add_argument("--pose-cfg", default=config.get("pose_cfg"))
    parser.add_argument("--no-skip-empty-files", action="store_true", default=bool(config.get("no_skip_empty_files", False)))
    parser.add_argument("--review-extra-app-arg", action="append", default=list(config.get("review_extra_app_args") or []))
    args = parser.parse_args()
    if not args.videos and not args.skip_extract:
        parser.error("--videos is required unless --skip-extract is set, either as an argument or in default_config.yaml")
    return args


def add_optional(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def build_extract_command(args: argparse.Namespace) -> list[str]:
    command = [
        args.python,
        str(EXTRACT_SCRIPT),
        str(resolve_project_path(args.videos)),
        "--step",
        str(args.frame_step),
        "--output",
        str(resolve_project_path(args.frames_output)),
        "--workers",
        str(args.frame_workers),
    ]
    command.append("--preserve-structure" if args.preserve_video_structure else "--flat-output")
    return command


def build_prelabel_command(args: argparse.Namespace) -> list[str]:
    command = [
        args.python,
        str(PRELABEL_SCRIPT),
        "--input",
        str(resolve_project_path(args.frames_output)),
        "--onnx-config",
        str(resolve_project_path(args.onnx_config)),
        "--sam3-checkpoint",
        str(resolve_project_path(args.sam3_checkpoint)),
        "--annotation-format",
        "json",
    ]
    add_optional(command, "--onnx-model-path", args.onnx_model_path)
    add_optional(command, "--model-name", args.model_name)
    add_optional(command, "--image-width", args.image_width)
    add_optional(command, "--image-height", args.image_height)
    add_optional(command, "--classes", args.classes)
    add_optional(command, "--score-threshold", args.score_threshold)
    add_optional(command, "--iou-threshold", args.iou_threshold)
    add_optional(command, "--device", args.device)
    add_optional(command, "--sam3-confidence-threshold", args.sam3_confidence_threshold)
    add_optional(command, "--template-top-k-per-class", args.template_top_k_per_class)
    add_optional(command, "--template-match-threshold", args.template_match_threshold)
    add_optional(command, "--fusion-iou-threshold", args.fusion_iou_threshold)
    return command


def build_review_export_command(args: argparse.Namespace) -> list[str]:
    command = [
        args.python,
        str(REVIEW_EXPORT_SCRIPT),
        "--images",
        str(resolve_project_path(args.frames_output)),
        "--mode",
        args.yolo_mode,
    ]
    add_optional(command, "--classes", args.classes)
    add_optional(command, "--pose-cfg", args.pose_cfg)
    if args.no_skip_empty_files:
        command.append("--no-skip-empty-files")
    for extra_arg in args.review_extra_app_arg:
        command.extend(["--extra-app-arg", extra_arg])
    return command


def print_command(title: str, command: list[str]) -> None:
    print(f"\n[{title}]")
    print(" ".join(command))


def run_command(title: str, command: list[str], dry_run: bool) -> None:
    print_command(title, command)
    if dry_run:
        return
    subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)


def validate_paths(args: argparse.Namespace) -> None:
    for path in [EXTRACT_SCRIPT, PRELABEL_SCRIPT, REVIEW_EXPORT_SCRIPT]:
        if not path.is_file():
            raise FileNotFoundError(f"Required component script missing: {path}")
    if not args.skip_extract and not resolve_project_path(args.videos).is_dir():
        raise NotADirectoryError(f"Video folder does not exist: {args.videos}")
    if args.skip_extract and not resolve_project_path(args.frames_output).is_dir():
        raise NotADirectoryError(f"Frame folder does not exist: {args.frames_output}")


def main() -> None:
    args = parse_args()
    validate_paths(args)

    if args.skip_extract:
        print(f"Skipping frame extraction; using frames under: {resolve_project_path(args.frames_output)}")
    else:
        run_command("1/3 Extract video frames", build_extract_command(args), args.dry_run)

    run_command("2/3 Run ONNX+SAM3 JSON pre-labeling", build_prelabel_command(args), args.dry_run)

    if args.skip_review:
        if args.dry_run:
            print("\nDry run only. No files were changed.")
            return
        onnx_config = load_yaml_config(resolve_project_path(args.onnx_config))
        class_names = onnx_config.get("classes", [])
        if class_names:
            frames_dir = resolve_project_path(args.frames_output)
            total = convert_json_to_yolo_txt(frames_dir, class_names)
            print(f"\nConverted {total} bounding boxes from JSON to YOLO .txt ({len(class_names)} classes)")
        return
    run_command("3/3 Review in X-AnyLabeling, then export YOLO on UI close", build_review_export_command(args), args.dry_run)

    if args.dry_run:
        print("\nDry run only. No files were changed.")
    else:
        print("\nDone. Frames, JSON pre-labels, and YOLO .txt labels are next to the extracted images.")


if __name__ == "__main__":
    main()
