#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "default_config.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ONNX_CONFIG = PROJECT_ROOT / "autoLabel" / "configs" / "onnx_inference.yaml"
DEFAULT_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _parse_scalar(value: str):
    value = value.strip()
    if value in {"[]", "{}"}:
        return [] if value == "[]" else {}
    if value.lower() in {"null", "none", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith("[") or value.startswith("{"):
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


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path | None
    relative_image: Path
    split: str


def parse_classes(value: object | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return [str(item) for item in value]

    text = str(value).strip()
    if not text:
        return None

    class_path = resolve_project_path(text)
    if class_path.is_file():
        if class_path.suffix.lower() == ".json":
            data = json.loads(class_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(item) for item in data]
            names = (data.get("names") or data.get("classes")) if isinstance(data, dict) else None
            if isinstance(names, list):
                return [str(item) for item in names]
            if isinstance(names, dict):
                return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
            raise ValueError(f"Cannot parse class names from {class_path}")

        content = class_path.read_text(encoding="utf-8")
        yaml_names = parse_yaml_names(content)
        if yaml_names is not None:
            return yaml_names
        if class_path.suffix.lower() in {".yaml", ".yml"}:
            raise ValueError(f"Cannot find names/classes in YAML class file: {class_path}")

        names = []
        for raw_line in content.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("- "):
                line = line[2:].strip()
            if ":" in line and not line.startswith(("'", '"')):
                _, line = line.split(":", 1)
                line = line.strip()
                if line.startswith("["):
                    parsed = _parse_scalar(line)
                    if isinstance(parsed, list):
                        return [str(item) for item in parsed]
            if line:
                names.append(line.strip("'\""))
        return names or None

    return [item.strip() for item in text.split(",") if item.strip()]


def parse_classes_source(value: object | None) -> list[str] | None:
    if value is None:
        return None

    text = str(value).strip()
    if text.lower() in {"", "none", "null", "~"}:
        return None

    source_path = resolve_project_path(text)
    if not source_path.is_file():
        raise FileNotFoundError(f"Class source file does not exist: {source_path}")
    return parse_classes(str(source_path))


def resolve_configured_classes(args: argparse.Namespace) -> tuple[list[str] | None, str]:
    explicit_classes = parse_classes(args.classes)
    if explicit_classes is not None:
        return explicit_classes, "--classes"

    source_classes = parse_classes_source(args.classes_source)
    if source_classes is not None:
        return source_classes, str(resolve_project_path(args.classes_source))

    return None, "YOLO label ids"


def parse_yaml_names(content: str) -> list[str] | None:
    names = []
    in_names = False
    names_indent = 0

    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if not in_names:
            if stripped.startswith("names:") or stripped.startswith("classes:"):
                names_indent = indent
                inline_value = stripped.split(":", 1)[1].strip()
                if inline_value:
                    parsed = _parse_scalar(inline_value)
                    if isinstance(parsed, list):
                        return [str(item) for item in parsed]
                    if isinstance(parsed, dict):
                        return [str(parsed[key]) for key in sorted(parsed, key=lambda item: int(item))]
                in_names = True
            continue

        if indent <= names_indent and not stripped.startswith("- "):
            break
        if stripped.startswith("- "):
            names.append(stripped[2:].strip().strip("'\""))
        elif ":" in stripped:
            _, label = stripped.split(":", 1)
            if label.strip():
                names.append(label.strip().strip("'\""))

    return names or None


def normalize_extensions(values: object | None) -> set[str]:
    if not values:
        return set(DEFAULT_IMAGE_EXTENSIONS)
    if isinstance(values, str):
        values = [values]
    return {ext.lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in values}


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def scan_images(input_root: Path, image_extensions: set[str]) -> list[Path]:
    return sorted(
        path
        for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() in image_extensions
    )


def paired_candidates(
    images: list[Path],
    input_root: Path,
    label_extension: str,
    missing_label_policy: str,
    preserve_relative_paths: bool,
) -> tuple[list[tuple[Path, Path | None, Path]], int]:
    candidates = []
    skipped_missing = 0
    missing = []

    for image_path in images:
        label_path = image_path.with_suffix(label_extension)
        has_label = label_path.is_file()
        if not has_label and missing_label_policy == "error":
            missing.append(label_path)
            continue
        if not has_label and missing_label_policy == "skip":
            skipped_missing += 1
            continue

        if preserve_relative_paths:
            relative_image = image_path.relative_to(input_root)
        else:
            relative_image = Path(image_path.name)
        candidates.append((image_path, label_path if has_label else None, relative_image))

    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:20])
        more = "" if len(missing) <= 20 else f"\n  ... and {len(missing) - 20} more"
        raise FileNotFoundError(f"Missing label files:\n{preview}{more}")
    return candidates, skipped_missing


def split_samples(
    candidates: list[tuple[Path, Path | None, Path]],
    train_ratio: float,
    seed: int,
) -> list[Sample]:
    shuffled = list(candidates)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_count = int(round(total * train_ratio))
    if 0 < train_ratio < 1 and total > 1:
        train_count = min(max(train_count, 1), total - 1)
    else:
        train_count = min(max(train_count, 0), total)

    samples = []
    for index, (image_path, label_path, relative_image) in enumerate(shuffled):
        split = "train" if index < train_count else "val"
        samples.append(Sample(image=image_path, label=label_path, relative_image=relative_image, split=split))
    return samples


def infer_class_names(samples: list[Sample], configured_classes: list[str] | None) -> list[str]:
    if configured_classes is not None:
        return configured_classes

    class_ids = set()
    for sample in samples:
        if sample.label is None or not sample.label.is_file():
            continue
        for raw_line in sample.label.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                class_ids.add(int(float(stripped.split()[0])))
            except (ValueError, IndexError):
                continue

    if not class_ids:
        return []
    return [f"class_{class_id}" for class_id in range(max(class_ids) + 1)]


def resolve_date_subdir(args: argparse.Namespace) -> str | None:
    if not args.use_date_subdir:
        return None

    configured = str(args.date_subdir or "auto").strip()
    if configured.lower() in {"", "none", "null", "~"}:
        return None
    if configured.lower() == "auto":
        configured = date.today().strftime(str(args.date_format or "%Y%m%d"))

    candidate = Path(configured)
    if candidate.is_absolute() or len(candidate.parts) != 1 or candidate.name in {"", ".", ".."}:
        raise ValueError("--date-subdir must be a single directory name, for example 20260520.")
    return candidate.name


def target_paths(
    output_root: Path,
    sample: Sample,
    label_extension: str,
    date_subdir: str | None,
) -> tuple[Path, Path]:
    image_base = output_root / "images" / sample.split
    label_base = output_root / "labels" / sample.split
    if date_subdir:
        image_base = image_base / date_subdir
        label_base = label_base / date_subdir

    image_target = image_base / sample.relative_image
    label_target = label_base / sample.relative_image.with_suffix(label_extension)
    return image_target, label_target


def validate_targets(
    samples: list[Sample],
    output_root: Path,
    label_extension: str,
    overwrite: bool,
    missing_label_policy: str,
    date_subdir: str | None,
) -> None:
    collisions = []
    seen = set()
    for sample in samples:
        image_target, label_target = target_paths(output_root, sample, label_extension, date_subdir)
        targets = [image_target]
        if sample.label is not None or missing_label_policy == "create_empty":
            targets.append(label_target)
        for target in targets:
            if target in seen:
                collisions.append(target)
            seen.add(target)
            if target.exists() and not overwrite:
                collisions.append(target)
    if collisions:
        preview = "\n".join(f"  - {path}" for path in collisions[:20])
        more = "" if len(collisions) <= 20 else f"\n  ... and {len(collisions) - 20} more"
        raise FileExistsError(f"Target files already exist or collide. Use --overwrite if intended:\n{preview}{more}")


def source_dirs_for_cleanup(samples: list[Sample], input_root: Path) -> list[Path]:
    dirs = set()
    for sample in samples:
        parent = sample.image.parent.resolve()
        if parent != input_root and is_relative_to(parent, input_root):
            dirs.add(parent)
    return sorted(dirs, key=lambda path: len(path.parts), reverse=True)


def contains_image_files(path: Path, image_extensions: set[str]) -> bool:
    return any(
        candidate.is_file() and candidate.suffix.lower() in image_extensions
        for candidate in path.rglob("*")
    )


def prune_empty_parents(start_dirs: list[Path], input_root: Path) -> int:
    candidates = set()
    for start_dir in start_dirs:
        current = start_dir.parent
        while current != input_root and is_relative_to(current, input_root):
            candidates.add(current)
            current = current.parent

    pruned = 0
    for directory in sorted(candidates, key=lambda path: len(path.parts), reverse=True):
        if not directory.exists():
            continue
        try:
            directory.rmdir()
            pruned += 1
        except OSError:
            pass
    return pruned


def cleanup_source_dirs(
    samples: list[Sample],
    input_root: Path,
    image_extensions: set[str],
) -> tuple[int, int, list[Path]]:
    cleanup_dirs = source_dirs_for_cleanup(samples, input_root)
    removed = 0
    skipped = []

    for directory in cleanup_dirs:
        if not directory.exists():
            continue
        if contains_image_files(directory, image_extensions):
            skipped.append(directory)
            continue
        shutil.rmtree(directory)
        removed += 1

    pruned = prune_empty_parents(cleanup_dirs, input_root)
    return removed, pruned, skipped


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def remove_target_if_needed(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        if path.is_dir():
            raise IsADirectoryError(f"Refusing to overwrite directory: {path}")
        path.unlink()


def transfer_file(source: Path, target: Path, operation: str, overwrite: bool) -> None:
    ensure_parent(target)
    remove_target_if_needed(target, overwrite)
    if operation == "copy":
        shutil.copy2(source, target)
    else:
        shutil.move(str(source), str(target))


def write_empty_label(target: Path, overwrite: bool) -> None:
    ensure_parent(target)
    remove_target_if_needed(target, overwrite)
    target.write_text("", encoding="utf-8")


def yaml_quote(value: object) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def write_data_yaml(output_root: Path, class_names: list[str]) -> Path:
    lines = [
        f"path: {yaml_quote(output_root)}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(class_names)}",
        "names:",
    ]
    lines.extend(f"  - {yaml_quote(name)}" for name in class_names)
    data_yaml = output_root / "data.yaml"
    ensure_parent(data_yaml)
    if data_yaml.is_dir():
        raise IsADirectoryError(f"Refusing to overwrite directory: {data_yaml}")
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data_yaml


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Skill default YAML config.")
    bootstrap_args, _ = bootstrap.parse_known_args()
    config = load_yaml_config(bootstrap_args.config)

    parser = argparse.ArgumentParser(
        description="Randomly split images and YOLO labels into a YOLO train/val dataset.",
        parents=[bootstrap],
    )
    parser.add_argument("--input", default=config.get("input"), help="Source image folder to scan recursively.")
    parser.add_argument("--output", default=config.get("output"), help="YOLO dataset output folder.")
    parser.add_argument("--train-ratio", type=float, default=float(config.get("train_ratio", 0.8)))
    parser.add_argument("--seed", type=int, default=int(config.get("seed", 42)))
    parser.add_argument(
        "--move",
        dest="operation",
        action="store_const",
        const="move",
        default=str(config.get("operation") or "move").lower(),
        help="Move files into the YOLO dataset output.",
    )
    parser.add_argument("--copy", dest="operation", action="store_const", const="copy", help="Copy files instead of moving.")
    parser.add_argument(
        "--preserve-relative-paths",
        dest="preserve_relative_paths",
        action="store_true",
        default=bool(config.get("preserve_relative_paths", True)),
    )
    parser.add_argument("--flat", dest="preserve_relative_paths", action="store_false", help="Flatten files into train/val folders.")
    parser.add_argument(
        "--missing-label-policy",
        choices=["create_empty", "skip", "error", "ignore"],
        default=str(config.get("missing_label_policy") or "create_empty"),
    )
    parser.add_argument(
        "--cleanup-source-dirs",
        dest="cleanup_source_dirs",
        action="store_true",
        default=bool(config.get("cleanup_source_dirs", False)),
        help="After a successful move, delete source image subdirectories that no longer contain images.",
    )
    parser.add_argument(
        "--keep-source-dirs",
        dest="cleanup_source_dirs",
        action="store_false",
        help="Do not delete source image directories after moving files.",
    )
    parser.add_argument(
        "--use-date-subdir",
        dest="use_date_subdir",
        action="store_true",
        default=bool(config.get("use_date_subdir", True)),
        help="Put moved files under images/train/<date> and labels/train/<date>.",
    )
    parser.add_argument(
        "--no-date-subdir",
        dest="use_date_subdir",
        action="store_false",
        help="Disable the train/val date directory layer.",
    )
    parser.add_argument("--date-subdir", default=config.get("date_subdir", "auto"), help="Date batch directory name, or auto.")
    parser.add_argument("--date-format", default=config.get("date_format") or "%Y%m%d", help="strftime format used when --date-subdir auto.")
    parser.add_argument("--label-extension", default=str(config.get("label_extension") or ".txt"))
    parser.add_argument("--image-ext", nargs="+", default=None, help="Override image extensions, for example --image-ext .jpg .png")
    default_classes_source = config.get("classes_source", str(DEFAULT_ONNX_CONFIG))
    parser.add_argument("--classes", default=config.get("classes"), help="Comma list or class file for data.yaml names.")
    parser.add_argument(
        "--classes-source",
        default=default_classes_source,
        help=(
            "Class YAML/JSON/text file used when --classes is omitted. "
            "Defaults to autoLabel/configs/onnx_inference.yaml."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", default=bool(config.get("overwrite", False)))
    parser.add_argument("--no-data-yaml", dest="write_data_yaml", action="store_false", default=bool(config.get("write_data_yaml", True)))
    parser.add_argument("--dry-run", action="store_true", help="Preview the split without moving or copying files.")
    args = parser.parse_args()

    if not args.input:
        parser.error("--input is required, either as an argument or in default_config.yaml")
    if not args.output:
        parser.error("--output is required, either as an argument or in default_config.yaml")
    return args


def validate_args(args: argparse.Namespace) -> tuple[Path, Path, set[str], str]:
    input_root = resolve_project_path(args.input).resolve()
    output_root = resolve_project_path(args.output).resolve()

    if not input_root.is_dir():
        raise NotADirectoryError(f"Input folder does not exist: {input_root}")
    if output_root == input_root or is_relative_to(output_root, input_root):
        raise ValueError("Output folder must be outside the input folder.")
    if not 0 <= args.train_ratio <= 1:
        raise ValueError("--train-ratio must be between 0 and 1.")
    if args.operation not in {"move", "copy"}:
        raise ValueError("--move/--copy operation must resolve to move or copy.")
    if args.operation == "copy" and args.cleanup_source_dirs:
        print("[WARN] cleanup_source_dirs is ignored when operation is copy.", file=sys.stderr)

    label_extension = args.label_extension if args.label_extension.startswith(".") else f".{args.label_extension}"
    image_extensions = normalize_extensions(args.image_ext or load_yaml_config(args.config).get("image_extensions"))
    return input_root, output_root, image_extensions, label_extension


def main() -> None:
    args = parse_args()
    input_root, output_root, image_extensions, label_extension = validate_args(args)

    images = scan_images(input_root, image_extensions)
    if not images:
        print(f"[INFO] No images found under {input_root}")
        return

    candidates, skipped_missing = paired_candidates(
        images=images,
        input_root=input_root,
        label_extension=label_extension,
        missing_label_policy=args.missing_label_policy,
        preserve_relative_paths=args.preserve_relative_paths,
    )
    if not candidates:
        raise RuntimeError("No usable image samples after applying missing-label policy.")

    samples = split_samples(candidates, args.train_ratio, args.seed)
    date_subdir = resolve_date_subdir(args)
    configured_classes, class_source = resolve_configured_classes(args)
    class_names = infer_class_names(samples, configured_classes)
    train_count = sum(1 for sample in samples if sample.split == "train")
    val_count = len(samples) - train_count

    validate_targets(
        samples=samples,
        output_root=output_root,
        label_extension=label_extension,
        overwrite=args.overwrite,
        missing_label_policy=args.missing_label_policy,
        date_subdir=date_subdir,
    )

    print(f"Input: {input_root}")
    print(f"Output: {output_root}")
    print(f"Operation: {args.operation}")
    print(f"Date batch directory: {date_subdir or 'disabled'}")
    print(f"Images found: {len(images)}")
    print(f"Usable samples: {len(samples)} ({train_count} train, {val_count} val), seed={args.seed}")
    if skipped_missing:
        print(f"Skipped images with missing labels: {skipped_missing}")
    if args.missing_label_policy == "create_empty":
        empty_count = sum(1 for sample in samples if sample.label is None)
        if empty_count:
            print(f"Empty label files to create: {empty_count}")
    if args.cleanup_source_dirs and args.operation == "move":
        cleanup_dirs = source_dirs_for_cleanup(samples, input_root)
        print(f"Source image directories to clean after move: {len(cleanup_dirs)}")
    print(f"Classes: {len(class_names)}")
    print(f"Class source: {class_source}")

    if args.dry_run:
        print("Dry run only. No files were changed.")
        return

    for sample in samples:
        image_target, label_target = target_paths(output_root, sample, label_extension, date_subdir)
        transfer_file(sample.image, image_target, args.operation, args.overwrite)
        if sample.label is not None:
            transfer_file(sample.label, label_target, args.operation, args.overwrite)
        elif args.missing_label_policy == "create_empty":
            write_empty_label(label_target, args.overwrite)

    if args.write_data_yaml:
        data_yaml = write_data_yaml(output_root, class_names)
        print(f"Wrote: {data_yaml}")

    if args.cleanup_source_dirs and args.operation == "move":
        removed, pruned, skipped = cleanup_source_dirs(samples, input_root, image_extensions)
        print(f"Removed source image directories: {removed}; pruned empty parent directories: {pruned}")
        if skipped:
            print(f"Skipped source image directories that still contain images: {len(skipped)}")

    print(f"Done. YOLO dataset is ready under: {output_root}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
