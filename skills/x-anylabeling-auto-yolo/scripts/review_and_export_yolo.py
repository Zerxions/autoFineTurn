from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[3]
X_ANYLABELING_ROOT = PROJECT_ROOT / "autoLabel" / "X-AnyLabeling"
APP_AUTO = X_ANYLABELING_ROOT / "anylabeling" / "app_auto.py"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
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


def load_yaml_config(path: str | Path) -> dict:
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
            "Open X-AnyLabeling on a pre-labeled image folder, then export "
            "same-folder YOLO labels after the UI closes."
        ),
        parents=[bootstrap],
    )
    parser.add_argument("--images", default=config.get("images"), help="Image folder to review.")
    parser.add_argument(
        "--classes",
        default=config.get("classes"),
        help="Class order as a comma list or a text/json/yaml file. If omitted, infer from JSON labels.",
    )
    parser.add_argument(
        "--mode",
        default=config.get("mode") or "detect",
        choices=["detect", "segment", "obb", "pose"],
        help="YOLO export mode. Use detect for rectangle boxes.",
    )
    parser.add_argument("--pose-cfg", default=config.get("pose_cfg"), help="Required only for --mode pose.")
    parser.add_argument("--python", default=config.get("python") or sys.executable, help="Python executable for X-AnyLabeling.")
    parser.add_argument("--app", default=config.get("app") or str(APP_AUTO), help="Path to anylabeling/app_auto.py.")
    parser.add_argument(
        "--work-dir",
        default=config.get("work_dir") or str(PROJECT_ROOT / ".x-anylabeling-auto-work"),
        help="X-AnyLabeling work directory.",
    )
    parser.add_argument(
        "--no-skip-empty-files",
        action="store_true",
        default=bool(config.get("no_skip_empty_files", False)),
        help="Also create empty .txt files for images without JSON labels or shapes.",
    )
    parser.add_argument(
        "--extra-app-arg",
        action="append",
        default=list(config.get("extra_app_args") or []),
        help="Extra argument passed through to app_auto.py. Repeat for multiple args.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved commands without opening the UI or converting labels.",
    )
    parser.add_argument(
        "--cleanup-only",
        action="store_true",
        default=bool(config.get("cleanup_only", False)),
        help="Only remove stale root-level duplicate JSON files and exit.",
    )
    args = parser.parse_args()
    if not args.images:
        parser.error("--images is required, either as an argument or in default_config.yaml")
    return args


def collect_images(image_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def image_parent_dirs(image_dir: Path) -> list[Path]:
    return sorted({path.parent for path in collect_images(image_dir)})


def find_flattened_duplicate_jsons(image_dir: Path) -> list[Path]:
    """Find stale root-level JSON files created by a prior flattened output_dir run."""
    root_image_stems = {
        path.stem
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    duplicates: list[Path] = []

    for image_path in collect_images(image_dir):
        if image_path.parent == image_dir:
            continue
        if image_path.stem in root_image_stems:
            continue

        duplicate = image_dir / f"{image_path.stem}.json"
        if not duplicate.is_file():
            continue

        try:
            data = json.loads(duplicate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        image_name = str(data.get("imagePath", "")).replace("\\", "/")
        if image_name in {image_path.name, str(image_path.relative_to(image_dir)).replace("\\", "/")}:
            duplicates.append(duplicate)

    return sorted(set(duplicates))


def remove_flattened_duplicate_jsons(image_dir: Path) -> list[Path]:
    removed: list[Path] = []
    for duplicate in find_flattened_duplicate_jsons(image_dir):
        duplicate.unlink()
        removed.append(duplicate)
    return removed


def parse_scalar_list(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in stripped.split(",") if part.strip()]


def read_classes_from_file(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get("classes", data.get("names", data.get("labels", [])))
        if isinstance(data, dict):
            return [str(data[key]).strip() for key in sorted(data, key=lambda item: int(item) if str(item).isdigit() else str(item))]
        if isinstance(data, list):
            return [str(item).strip() for item in data if str(item).strip()]
    classes: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- "):
            stripped = stripped[2:].strip()
        if ":" in stripped and not stripped.startswith(("http://", "https://")):
            _, value = stripped.split(":", 1)
            stripped = value.strip()
        stripped = stripped.strip("'\"")
        if stripped:
            classes.append(stripped)
    return classes


def resolve_user_classes(value: str | None) -> list[str]:
    if not value:
        return []
    path = resolve_project_path(value)
    if path.is_file():
        return unique_preserving_order(read_classes_from_file(path))
    return unique_preserving_order(parse_scalar_list(value))


def iter_json_label_files(image_dir: Path) -> Iterable[Path]:
    for image_path in collect_images(image_dir):
        label_path = image_path.with_suffix(".json")
        if label_path.is_file():
            yield label_path


def infer_classes_from_json_labels(image_dir: Path) -> list[str]:
    classes: list[str] = []
    for label_path in iter_json_label_files(image_dir):
        try:
            data = json.loads(label_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for shape in data.get("shapes", []):
            label = str(shape.get("label", "")).strip()
            if label:
                classes.append(label)
    return unique_preserving_order(classes)


def unique_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def write_classes_file(classes: list[str], directory: Path) -> Path:
    path = directory / "classes.txt"
    path.write_text("\n".join(classes) + "\n", encoding="utf-8")
    return path


def build_app_command(args: argparse.Namespace, image_dir: Path, classes: list[str]) -> list[str]:
    app_path = resolve_project_path(args.app)
    work_dir = resolve_project_path(args.work_dir)
    command = [
        args.python,
        str(app_path),
        "--filename",
        str(image_dir),
        "--autosave",
        "--nodata",
        "--no-auto-update-check",
        "--work-dir",
        str(work_dir),
    ]
    if classes:
        command.extend(["--labels", ",".join(classes)])
    command.extend(args.extra_app_arg)
    return command


def build_convert_command(
    args: argparse.Namespace,
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
    classes_file: Path,
) -> list[str]:
    app_path = resolve_project_path(args.app)
    command = [
        args.python,
        str(app_path),
        "convert",
        "--task",
        "xlabel2yolo",
        "--mode",
        args.mode,
        "--images",
        str(image_dir),
        "--labels",
        str(label_dir),
        "--output",
        str(output_dir),
        "--classes",
        str(classes_file),
    ]
    if args.pose_cfg:
        command.extend(["--pose-cfg", str(resolve_project_path(args.pose_cfg))])
    if not args.no_skip_empty_files:
        command.append("--skip-empty-files")
    return command


def main() -> None:
    args = parse_args()
    image_dir = resolve_project_path(args.images).resolve()
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image folder does not exist: {image_dir}")
    app_path = resolve_project_path(args.app)
    if not app_path.is_file():
        raise FileNotFoundError(f"app_auto.py does not exist: {args.app}")
    if args.mode == "pose" and not args.pose_cfg:
        raise ValueError("--pose-cfg is required when --mode pose")

    images = collect_images(image_dir)
    if not images:
        raise ValueError(f"No supported images found under: {image_dir}")

    explicit_classes = resolve_user_classes(args.classes)
    initial_classes = explicit_classes or infer_classes_from_json_labels(image_dir)
    app_command = build_app_command(args, image_dir, initial_classes)

    if args.cleanup_only:
        duplicates = find_flattened_duplicate_jsons(image_dir)
        if args.dry_run:
            print("Would remove flattened duplicate JSON files:")
            for path in duplicates:
                print(f"  {path}")
            print(f"Total: {len(duplicates)}")
            return
        removed = remove_flattened_duplicate_jsons(image_dir)
        print(f"Removed {len(removed)} flattened duplicate JSON file(s).")
        return

    if args.dry_run:
        final_classes = explicit_classes or initial_classes
        print(f"Images: {len(images)}")
        print(f"Initial classes: {final_classes}")
        stale_duplicates = find_flattened_duplicate_jsons(image_dir)
        if stale_duplicates:
            print("Would remove flattened duplicate JSON files:")
            for path in stale_duplicates:
                print(f"  {path}")
        print("App command:")
        print(" ".join(app_command))
        print("After UI close: re-read JSON labels, write a temporary classes.txt, then run xlabel2yolo.")
        return

    resolve_project_path(args.work_dir).mkdir(parents=True, exist_ok=True)
    removed_before = remove_flattened_duplicate_jsons(image_dir)
    if removed_before:
        print(f"Removed {len(removed_before)} flattened duplicate JSON file(s) before opening UI.")

    print(f"Opening X-AnyLabeling for {len(images)} images: {image_dir}")
    subprocess.run(app_command, cwd=str(X_ANYLABELING_ROOT), check=True)

    removed_after = remove_flattened_duplicate_jsons(image_dir)
    if removed_after:
        print(f"Removed {len(removed_after)} flattened duplicate JSON file(s) after closing UI.")

    final_classes = explicit_classes or infer_classes_from_json_labels(image_dir)
    if not final_classes:
        raise ValueError(
            "No classes found. Pass --classes or keep at least one labeled JSON shape before closing the UI."
        )

    with tempfile.TemporaryDirectory(prefix="xanylabeling-yolo-") as tmpdir:
        classes_file = write_classes_file(final_classes, Path(tmpdir))
        for directory in image_parent_dirs(image_dir):
            convert_command = build_convert_command(
                args,
                image_dir=directory,
                label_dir=directory,
                output_dir=directory,
                classes_file=classes_file,
            )
            print(f"Exporting YOLO labels to: {directory}")
            subprocess.run(convert_command, cwd=str(X_ANYLABELING_ROOT), check=True)
    print("Done. YOLO .txt files are next to the images.")


if __name__ == "__main__":
    main()
