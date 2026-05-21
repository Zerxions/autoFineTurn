from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ONNX_CONFIG = PROJECT_ROOT / "autoLabel" / "configs" / "onnx_inference.yaml"
DEFAULT_SAM3_CHECKPOINT = PROJECT_ROOT / "autoLabel" / "sam3" / "models" / "sam3.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "autoLabel" / "output" / "openclaw_prelabels"
DEFAULT_SKILL_CONFIG = Path(__file__).resolve().parents[1] / "default_config.yaml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
cv2: Any = None
np: Any = None
yaml: Any = None


def load_common_dependencies(require_vision: bool = True) -> None:
    global cv2, np

    if require_vision and (cv2 is None or np is None):
        import cv2 as cv2_module
        import numpy as np_module

        cv2 = cv2_module
        np = np_module


def try_load_yaml_module() -> Any:
    global yaml
    if yaml is not None:
        return yaml
    try:
        import yaml as yaml_module
    except ModuleNotFoundError:
        return None
    yaml = yaml_module
    return yaml


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"", "null", "None", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if (value.startswith("'") and value.endswith("'")) or (
        value.startswith('"') and value.endswith('"')
    ):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def simple_yaml_load(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    current_key: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0 and ":" in stripped:
            key, value = stripped.split(":", 1)
            current_key = key.strip()
            value = value.strip()
            result[current_key] = parse_scalar(value) if value else {}
            continue

        if current_key is None:
            continue
        if stripped.startswith("- "):
            if not isinstance(result.get(current_key), list):
                result[current_key] = []
            result[current_key].append(parse_scalar(stripped[2:]))
            continue
        if ":" in stripped:
            if not isinstance(result.get(current_key), dict):
                result[current_key] = {}
            key, value = stripped.split(":", 1)
            result[current_key][key.strip()] = parse_scalar(value)

    return result


def load_structured_text(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped[0] in {"[", "{"}:
        return json.loads(stripped)

    yaml_module = try_load_yaml_module()
    if yaml_module is not None:
        return yaml_module.safe_load(text)
    return simple_yaml_load(text)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


@dataclass(frozen=True)
class TemplateItem:
    template_id: str
    class_id: int
    class_name: str
    patch_image: Any
    patch_path: Path | None
    source_image: str
    source_box: list[float]
    quality: float
    onnx_score: float | None
    sam3_score: float | None
    width: int
    height: int


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--skill-config", default=str(DEFAULT_SKILL_CONFIG), help="Skill default YAML config.")
    bootstrap_args, _ = bootstrap.parse_known_args()
    config = load_structured_text(Path(bootstrap_args.skill_config).expanduser().read_text(encoding="utf-8")) if Path(bootstrap_args.skill_config).expanduser().is_file() else {}

    parser = argparse.ArgumentParser(
        description=(
            "OpenClaw auto pre-label pipeline: ONNX detect -> SAM3 box segmentation "
            "-> edge-energy refinement -> auto template library -> template recall "
            "-> fused pre-annotations."
        ),
        parents=[bootstrap],
    )
    parser.add_argument(
        "--input",
        default=config.get("input"),
        help="Image directory to process recursively. A single image path is also accepted.",
    )
    parser.add_argument(
        "--output-dir",
        default=config.get("output_dir") or str(DEFAULT_OUTPUT_DIR),
        help="Optional artifact directory, only used with --save-artifacts.",
    )
    parser.add_argument("--onnx-config", default=config.get("onnx_config") or str(DEFAULT_ONNX_CONFIG))
    parser.add_argument("--onnx-model-path", default=config.get("onnx_model_path"))
    parser.add_argument("--model-name", choices=["yolo12", "yolo26"], default=config.get("model_name"))
    parser.add_argument("--image-width", type=int, default=config.get("image_width"))
    parser.add_argument("--image-height", type=int, default=config.get("image_height"))
    parser.add_argument("--classes", default=config.get("classes"), help="Comma list, JSON/YAML list, or class-name file.")
    parser.add_argument("--score-threshold", type=float, default=config.get("score_threshold"))
    parser.add_argument("--iou-threshold", type=float, default=config.get("iou_threshold"))
    parser.add_argument("--sam3-checkpoint", default=config.get("sam3_checkpoint") or str(DEFAULT_SAM3_CHECKPOINT))
    parser.add_argument("--device", default=config.get("device"), help="cuda, cpu, or empty for auto.")
    parser.add_argument("--sam3-confidence-threshold", type=float, default=config.get("sam3_confidence_threshold", 0.5))
    parser.add_argument("--sam3-batch-size", type=int, default=config.get("sam3_batch_size", 16))
    parser.add_argument("--energy-search-radius", type=int, default=config.get("energy_search_radius", 10))
    parser.add_argument("--template-top-k-per-class", type=int, default=config.get("template_top_k_per_class", 20))
    parser.add_argument("--template-min-onnx-score", type=float, default=config.get("template_min_onnx_score", 0.55))
    parser.add_argument("--template-min-sam3-score", type=float, default=config.get("template_min_sam3_score", 0.55))
    parser.add_argument("--template-min-fill-ratio", type=float, default=config.get("template_min_fill_ratio", 0.08))
    parser.add_argument("--template-max-fill-ratio", type=float, default=config.get("template_max_fill_ratio", 0.98))
    parser.add_argument("--template-min-area", type=float, default=config.get("template_min_area", 32.0))
    parser.add_argument("--template-match-threshold", type=float, default=config.get("template_match_threshold", 0.72))
    parser.add_argument("--template-scales", default=config.get("template_scales") or "0.75,0.9,1.0,1.1,1.25")
    parser.add_argument("--template-max-candidates-per-image", type=int, default=config.get("template_max_candidates_per_image", 80))
    parser.add_argument("--template-skip-iou", type=float, default=config.get("template_skip_iou", 0.65))
    parser.add_argument("--fusion-iou-threshold", type=float, default=config.get("fusion_iou_threshold", 0.5))
    parser.add_argument(
        "--annotation-format",
        choices=["json"],
        default=config.get("annotation_format") or "json",
        help="Only the sample JSON rectangle format is supported for this skill.",
    )
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        default=bool(config.get("save_artifacts", False)),
        help="Save effective_config.json, summary.json, and template patch artifacts.",
    )
    parser.add_argument("--max-polygon-points", type=int, default=config.get("max_polygon_points", 96))
    parser.add_argument("--dry-run", action="store_true", help="Validate config and print resolved settings.")
    args = parser.parse_args()
    if not args.input:
        parser.error("--input is required, either as an argument or in default_config.yaml")
    return args


def ensure_project_imports() -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def parse_classes(value: str | None) -> list[str] | None:
    if not value:
        return None

    candidate = resolve_project_path(value)
    if candidate.is_file():
        text = candidate.read_text(encoding="utf-8")
        if candidate.suffix.lower() in {".yaml", ".yml", ".json"}:
            parsed = load_structured_text(text)
            if isinstance(parsed, dict):
                parsed = parsed.get("classes", parsed.get("names"))
            if isinstance(parsed, Sequence) and not isinstance(parsed, str):
                return [str(item) for item in parsed]
        return [line.strip() for line in text.splitlines() if line.strip()]

    stripped = value.strip()
    if stripped.startswith("["):
        parsed = load_structured_text(stripped)
        if isinstance(parsed, Sequence) and not isinstance(parsed, str):
            return [str(item) for item in parsed]

    return [part.strip() for part in value.split(",") if part.strip()]


def parse_scales(value: str) -> list[float]:
    scales = [float(part.strip()) for part in value.split(",") if part.strip()]
    return [scale for scale in scales if scale > 0]


def collect_images(input_path: str | Path) -> list[Path]:
    path = resolve_project_path(input_path)
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image suffix: {path}")
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"Input path does not exist: {path}")


def load_onnx_config(args: argparse.Namespace) -> dict[str, Any]:
    config_path = resolve_project_path(args.onnx_config)
    with open(config_path, "r", encoding="utf-8") as f:
        config = load_structured_text(f.read()) or {}

    if args.model_name:
        config["model_name"] = args.model_name
    if args.onnx_model_path:
        config["model_path"] = str(resolve_project_path(args.onnx_model_path))
    config.setdefault("model_path", "")

    if args.image_width or args.image_height:
        size = dict(config.get("image_size") or {})
        if args.image_width:
            size["width"] = args.image_width
        if args.image_height:
            size["height"] = args.image_height
        config["image_size"] = size

    classes = parse_classes(args.classes)
    if classes is not None:
        config["classes"] = classes
    if args.score_threshold is not None:
        config["score_threshold"] = args.score_threshold
    if args.iou_threshold is not None:
        config["iou_threshold"] = args.iou_threshold

    return config


def validate_minimal_config(config: dict[str, Any]) -> None:
    missing = [key for key in ["model_name", "image_size", "classes"] if key not in config]
    if missing:
        raise KeyError(f"Missing config keys: {missing}")
    if str(config["model_name"]).lower() not in {"yolo12", "yolo26"}:
        raise ValueError("model_name must be yolo12 or yolo26")
    for key in ["width", "height"]:
        if key not in config["image_size"]:
            raise KeyError(f"Missing image_size.{key}")


def clip_box(box: Sequence[float], width: int, height: int) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = min(max(x1, 0.0), max(width - 1.0, 0.0))
    y1 = min(max(y1, 0.0), max(height - 1.0, 0.0))
    x2 = min(max(x2, x1 + 1.0), float(width))
    y2 = min(max(y2, y1 + 1.0), float(height))
    return [x1, y1, x2, y2]


def box_area(box: Sequence[float]) -> float:
    return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = box_area(a) + box_area(b) - inter
    return inter / max(union, 1e-6)


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def normalize_masks(value: Any) -> np.ndarray:
    masks = tensor_to_numpy(value)
    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None, ...]
    return masks.astype(bool)


def mask_to_box(mask: np.ndarray, fallback_box: Sequence[float], width: int, height: int) -> list[float]:
    if mask.size == 0 or not mask.any():
        return clip_box(fallback_box, width, height)
    ys, xs = np.where(mask.astype(bool))
    return clip_box([float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)], width, height)


def edge_energy(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = cv2.magnitude(grad_x, grad_y)
    return energy / max(float(energy.max()), 1.0)


def refine_box_by_energy(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    fallback_box: Sequence[float],
    search_radius: int,
) -> list[float]:
    height, width = image_bgr.shape[:2]
    base = mask_to_box(mask, fallback_box, width, height)
    x1, y1, x2, y2 = [int(round(v)) for v in base]
    if x2 - x1 < 2 or y2 - y1 < 2:
        return clip_box(base, width, height)

    energy = edge_energy(image_bgr)
    radius = max(0, int(search_radius))

    def best_x(center: int, y_start: int, y_stop: int) -> int:
        low = max(0, center - radius)
        high = min(width - 1, center + radius)
        y_start = max(0, min(y_start, height - 1))
        y_stop = max(y_start + 1, min(y_stop, height))
        scores = [(float(energy[y_start:y_stop, x].mean()), x) for x in range(low, high + 1)]
        return max(scores)[1] if scores else center

    def best_y(center: int, x_start: int, x_stop: int) -> int:
        low = max(0, center - radius)
        high = min(height - 1, center + radius)
        x_start = max(0, min(x_start, width - 1))
        x_stop = max(x_start + 1, min(x_stop, width))
        scores = [(float(energy[y, x_start:x_stop].mean()), y) for y in range(low, high + 1)]
        return max(scores)[1] if scores else center

    refined_x1 = best_x(x1, y1, y2)
    refined_x2 = best_x(x2, y1, y2)
    refined_y1 = best_y(y1, x1, x2)
    refined_y2 = best_y(y2, x1, x2)
    return clip_box([refined_x1, refined_y1, refined_x2, refined_y2], width, height)


def mask_to_polygon(mask: np.ndarray, max_points: int) -> list[list[float]]:
    if mask.size == 0 or not mask.any():
        return []
    mask_u8 = mask.astype("uint8") * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.0, 0.003 * perimeter)
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(approx) > max_points:
        indices = np.linspace(0, len(approx) - 1, max_points, dtype=int)
        approx = approx[indices]
    if len(approx) < 3:
        return []
    return [[float(x), float(y)] for x, y in approx.tolist()]


def rectangle_polygon(box: Sequence[float]) -> list[list[float]]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def chunked(items: Sequence[dict[str, Any]], chunk_size: int) -> Iterable[Sequence[dict[str, Any]]]:
    size = max(1, int(chunk_size))
    for start in range(0, len(items), size):
        yield items[start : start + size]


def build_annotation(
    detection: dict[str, Any],
    image_bgr: np.ndarray,
    mask: np.ndarray,
    sam_box: Sequence[float],
    sam3_score: float,
    source: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    height, width = image_bgr.shape[:2]
    prompt_box = clip_box(detection["box"], width, height)
    initial_box = mask_to_box(mask, sam_box or prompt_box, width, height)
    refined_box = refine_box_by_energy(image_bgr, mask, initial_box, args.energy_search_radius)
    polygon = mask_to_polygon(mask, args.max_polygon_points) or rectangle_polygon(refined_box)
    mask_area = float(np.count_nonzero(mask)) if mask.size else 0.0
    fill_ratio = mask_area / max(box_area(refined_box), 1.0)

    onnx_score = detection.get("onnx_score", detection.get("score"))
    template_score = detection.get("template_score")
    if template_score is not None:
        fused_score = 0.6 * float(sam3_score) + 0.4 * float(template_score)
    else:
        fused_score = 0.55 * float(onnx_score or 0.0) + 0.45 * float(sam3_score)

    return {
        "class_id": int(detection["class_id"]),
        "class_name": str(detection["class_name"]),
        "box": [round(float(v), 3) for v in refined_box],
        "prompt_box": [round(float(v), 3) for v in prompt_box],
        "polygon": polygon,
        "score": round(float(fused_score), 6),
        "onnx_score": None if onnx_score is None else round(float(onnx_score), 6),
        "sam3_score": round(float(sam3_score), 6),
        "template_score": None if template_score is None else round(float(template_score), 6),
        "template_id": detection.get("template_id"),
        "source": source,
        "mask_area": round(mask_area, 3),
        "fill_ratio": round(float(fill_ratio), 6),
        "_mask": mask,
    }


def segment_detections(
    sam3: Any,
    image_path: Path,
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    source: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    if not detections:
        return annotations

    for chunk in chunked(detections, args.sam3_batch_size):
        boxes = [item["box"] for item in chunk]
        masks, sam_boxes, sam_scores = sam3.segment(
            image=image_path,
            boxes=boxes,
            box_format="xyxy",
            normalized=False,
            return_cpu=True,
        )
        mask_array = normalize_masks(masks)
        box_array = tensor_to_numpy(sam_boxes).reshape(-1, 4)
        score_array = tensor_to_numpy(sam_scores).reshape(-1)
        count = min(len(chunk), len(mask_array), len(box_array), len(score_array))

        if count != len(chunk):
            print(
                f"Warning: SAM3 returned {count} items for {len(chunk)} prompts on {image_path}."
            )
        for idx in range(count):
            annotations.append(
                build_annotation(
                    dict(chunk[idx]),
                    image_bgr=image_bgr,
                    mask=mask_array[idx],
                    sam_box=box_array[idx].tolist(),
                    sam3_score=float(score_array[idx]),
                    source=source,
                    args=args,
                )
            )
    return annotations


def normalize_onnx_detection(detection: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(detection)
    normalized["onnx_score"] = float(detection.get("score", 0.0))
    normalized["class_id"] = int(detection["class_id"])
    normalized["class_name"] = str(detection["class_name"])
    normalized["box"] = [float(v) for v in detection["box"]]
    return normalized


def template_quality(annotation: dict[str, Any], args: argparse.Namespace) -> float | None:
    onnx_score = annotation.get("onnx_score")
    sam3_score = annotation.get("sam3_score")
    fill_ratio = float(annotation.get("fill_ratio", 0.0))
    area = box_area(annotation["box"])

    if onnx_score is None or float(onnx_score) < args.template_min_onnx_score:
        return None
    if sam3_score is None or float(sam3_score) < args.template_min_sam3_score:
        return None
    if fill_ratio < args.template_min_fill_ratio or fill_ratio > args.template_max_fill_ratio:
        return None
    if area < args.template_min_area:
        return None

    compactness = 1.0 - min(abs(fill_ratio - 0.55), 0.55) / 0.55
    return 0.45 * float(onnx_score) + 0.45 * float(sam3_score) + 0.10 * compactness


def select_template_annotations(
    image_records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[tuple[Path, dict[str, Any], float]]:
    grouped: dict[int, list[tuple[Path, dict[str, Any], float]]] = {}
    for record in image_records:
        image_path = Path(record["image_path"])
        for annotation in record["first_round"]:
            quality = template_quality(annotation, args)
            if quality is None:
                continue
            grouped.setdefault(int(annotation["class_id"]), []).append((image_path, annotation, quality))

    selected: list[tuple[Path, dict[str, Any], float]] = []
    for items in grouped.values():
        items.sort(key=lambda item: item[2], reverse=True)
        selected.extend(items[: args.template_top_k_per_class])
    return selected


def build_template_library(
    selected: list[tuple[Path, dict[str, Any], float]],
    output_dir: Path | None = None,
    save_artifacts: bool = False,
) -> list[TemplateItem]:
    template_root = output_dir / "template_library" if output_dir is not None else None
    if save_artifacts and template_root is not None:
        template_root.mkdir(parents=True, exist_ok=True)
    templates: list[TemplateItem] = []

    for index, (image_path, annotation, quality) in enumerate(selected, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: failed to read template source image: {image_path}")
            continue
        height, width = image.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in clip_box(annotation["box"], width, height)]
        if x2 <= x1 or y2 <= y1:
            continue
        patch = image[y1:y2, x1:x2]
        if patch.size == 0:
            continue

        class_name = str(annotation["class_name"])
        safe_class = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in class_name)
        template_id = f"{index:04d}_{safe_class}"
        patch_path: Path | None = None

        mask = annotation.get("_mask")
        if isinstance(mask, np.ndarray) and mask.size:
            mask_crop = (mask[y1:y2, x1:x2].astype("uint8") * 255)
            patch_image = cv2.cvtColor(patch, cv2.COLOR_BGR2BGRA)
            patch_image[:, :, 3] = mask_crop
        else:
            patch_image = patch.copy()

        if save_artifacts and template_root is not None:
            class_dir = template_root / safe_class
            class_dir.mkdir(parents=True, exist_ok=True)
            patch_path = class_dir / f"{template_id}.png"
            cv2.imwrite(str(patch_path), patch_image)

        templates.append(
            TemplateItem(
                template_id=template_id,
                class_id=int(annotation["class_id"]),
                class_name=class_name,
                patch_image=patch_image,
                patch_path=patch_path,
                source_image=str(image_path),
                source_box=[float(v) for v in annotation["box"]],
                quality=round(float(quality), 6),
                onnx_score=annotation.get("onnx_score"),
                sam3_score=annotation.get("sam3_score"),
                width=int(x2 - x1),
                height=int(y2 - y1),
            )
        )

    if save_artifacts and template_root is not None:
        metadata_path = template_root / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump([template_to_json(item) for item in templates], f, ensure_ascii=False, indent=2)
    return templates


def template_to_json(item: TemplateItem) -> dict[str, Any]:
    return {
        "template_id": item.template_id,
        "class_id": item.class_id,
        "class_name": item.class_name,
        "patch_path": None if item.patch_path is None else str(item.patch_path),
        "source_image": item.source_image,
        "source_box": item.source_box,
        "quality": item.quality,
        "onnx_score": item.onnx_score,
        "sam3_score": item.sam3_score,
        "width": item.width,
        "height": item.height,
    }


def image_for_matching(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    edges = cv2.Canny(gray, 50, 150)
    return edges if int(edges.sum()) > 0 else gray


def template_for_matching(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 3 and patch.shape[2] == 4:
        patch = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif patch.ndim == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    patch = cv2.equalizeHist(patch)
    edges = cv2.Canny(patch, 50, 150)
    return edges if np.count_nonzero(edges) >= 8 else patch


def match_template_on_image(
    image_match: np.ndarray,
    template: TemplateItem,
    scales: list[float],
    threshold: float,
    max_candidates: int,
) -> list[dict[str, Any]]:
    patch = template.patch_image
    if patch is None and template.patch_path is not None:
        patch = cv2.imread(str(template.patch_path), cv2.IMREAD_UNCHANGED)
    if patch is None:
        print(f"Warning: failed to read template patch: {template.template_id}")
        return []

    template_match = template_for_matching(patch)
    image_h, image_w = image_match.shape[:2]
    candidates: list[dict[str, Any]] = []

    for scale in scales:
        target_w = max(4, int(round(template_match.shape[1] * scale)))
        target_h = max(4, int(round(template_match.shape[0] * scale)))
        if target_w >= image_w or target_h >= image_h:
            continue
        resized = cv2.resize(template_match, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if float(np.std(resized)) < 1e-6:
            continue

        score_map = cv2.matchTemplate(image_match, resized, cv2.TM_CCOEFF_NORMED)
        score_map = np.nan_to_num(score_map, nan=-1.0, posinf=-1.0, neginf=-1.0)
        ys, xs = np.where(score_map >= threshold)
        if len(xs) == 0:
            continue

        values = score_map[ys, xs]
        order = values.argsort()[::-1][: max_candidates]
        for idx in order:
            x = int(xs[idx])
            y = int(ys[idx])
            score = float(values[idx])
            candidates.append(
                {
                    "class_id": template.class_id,
                    "class_name": template.class_name,
                    "box": [float(x), float(y), float(x + target_w), float(y + target_h)],
                    "score": score,
                    "template_score": score,
                    "template_id": template.template_id,
                }
            )

    candidates.sort(key=lambda item: float(item["template_score"]), reverse=True)
    return nms_candidates(candidates, iou_threshold=0.35)[:max_candidates]


def nms_candidates(candidates: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda item: float(item.get("score", 0.0)), reverse=True):
        if all(box_iou(candidate["box"], other["box"]) <= iou_threshold for other in kept):
            kept.append(candidate)
    return kept


def propose_template_candidates(
    image_bgr: np.ndarray,
    templates: list[TemplateItem],
    first_round: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    if not templates:
        return []
    image_match = image_for_matching(image_bgr)
    scales = parse_scales(args.template_scales)
    all_candidates: list[dict[str, Any]] = []

    per_template_limit = max(5, math.ceil(args.template_max_candidates_per_image / max(len(templates), 1)))
    for template in templates:
        all_candidates.extend(
            match_template_on_image(
                image_match,
                template=template,
                scales=scales,
                threshold=args.template_match_threshold,
                max_candidates=per_template_limit,
            )
        )

    filtered: list[dict[str, Any]] = []
    for candidate in nms_candidates(all_candidates, iou_threshold=0.35):
        duplicate = False
        for annotation in first_round:
            if int(annotation["class_id"]) != int(candidate["class_id"]):
                continue
            if box_iou(annotation["box"], candidate["box"]) >= args.template_skip_iou:
                duplicate = True
                break
        if not duplicate:
            filtered.append(candidate)
        if len(filtered) >= args.template_max_candidates_per_image:
            break
    return filtered


def fuse_annotations(annotations: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    by_class: dict[int, list[dict[str, Any]]] = {}
    for annotation in annotations:
        by_class.setdefault(int(annotation["class_id"]), []).append(annotation)

    fused: list[dict[str, Any]] = []
    for items in by_class.values():
        class_kept: list[dict[str, Any]] = []
        items.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        for item in items:
            if all(box_iou(item["box"], kept["box"]) <= iou_threshold for kept in class_kept):
                class_kept.append(item)
        fused.extend(class_kept)
    fused.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return fused


def drop_internal_masks(records: list[dict[str, Any]], keys: Sequence[str]) -> None:
    for record in records:
        for key in keys:
            for annotation in record.get(key, []):
                annotation.pop("_mask", None)


def public_annotation(annotation: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in annotation.items() if not key.startswith("_")}


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_labelme_like_json(
    image_path: Path,
    image_bgr: Any,
    annotations: list[dict[str, Any]],
    output_path: Path,
) -> None:
    height, width = image_bgr.shape[:2]
    shapes = []
    for annotation in annotations:
        x1, y1, x2, y2 = [float(v) for v in annotation["box"]]
        shapes.append(
            {
                "kie_linking": [],
                "label": annotation["class_name"],
                "score": annotation.get("score"),
                "points": [
                    [x1, y1],
                    [x2, y1],
                    [x2, y2],
                    [x1, y2],
                ],
                "group_id": None,
                "description": None,
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
            }
        )

    payload = {
        "version": "2.4.4",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path.name,
        "imageData": None,
        "imageHeight": int(height),
        "imageWidth": int(width),
        "description": "",
    }
    write_json(output_path, payload)


def write_preannotations(
    image_path: Path,
    image_bgr: np.ndarray,
    fused: list[dict[str, Any]],
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    public = [public_annotation(item) for item in fused]
    write_labelme_like_json(image_path, image_bgr, public, image_path.with_suffix(".json"))


def run_pipeline(args: argparse.Namespace) -> None:
    load_common_dependencies(require_vision=not args.dry_run)
    output_dir = resolve_project_path(args.output_dir)

    onnx_config = load_onnx_config(args)
    validate_minimal_config(onnx_config)
    image_paths = collect_images(args.input)
    if not image_paths:
        raise ValueError(f"No images found under: {args.input}")

    effective_config = {
        "input": str(resolve_project_path(args.input)),
        "json_label_output": "next_to_each_image",
        "artifact_output_dir": str(output_dir),
        "onnx_config": str(resolve_project_path(args.onnx_config)),
        "onnx_runtime": onnx_config,
        "sam3_checkpoint": str(resolve_project_path(args.sam3_checkpoint)),
        "sam3_confidence_threshold": args.sam3_confidence_threshold,
        "energy_search_radius": args.energy_search_radius,
        "template_top_k_per_class": args.template_top_k_per_class,
        "template_match_threshold": args.template_match_threshold,
        "template_scales": parse_scales(args.template_scales),
        "fusion_iou_threshold": args.fusion_iou_threshold,
        "annotation_format": args.annotation_format,
    }

    if args.dry_run:
        print(json.dumps({"images": len(image_paths), **effective_config}, ensure_ascii=False, indent=2))
        return

    if args.save_artifacts:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "effective_config.json", effective_config)

    ensure_project_imports()
    from autoLabel.onnx import inference as onnx_infer
    from autoLabel.sam3.infer import Sam3Inferencer

    onnx_infer.validate_config(onnx_config)
    session = onnx_infer.create_session(onnx_config)
    input_name = onnx_infer.resolve_input_name(session)
    sam3 = Sam3Inferencer(
        checkpoint_path=resolve_project_path(args.sam3_checkpoint),
        device=args.device,
        confidence_threshold=args.sam3_confidence_threshold,
    )

    image_records: list[dict[str, Any]] = []
    print(f"Round 1: ONNX -> SAM3 box segmentation -> energy boundary refinement ({len(image_paths)} images)")
    for image_index, image_path in enumerate(image_paths, start=1):
        result = onnx_infer.infer_image(image_path, session, onnx_config, input_name)
        image_bgr = result["image"]
        detections = [normalize_onnx_detection(item) for item in result["predictions"]]
        first_round = segment_detections(
            sam3,
            image_path=image_path,
            image_bgr=image_bgr,
            detections=detections,
            source="onnx_sam3_energy",
            args=args,
        )
        image_records.append(
            {
                "image_path": str(image_path),
                "width": int(image_bgr.shape[1]),
                "height": int(image_bgr.shape[0]),
                "first_round": first_round,
                "template_round": [],
                "fused": [],
            }
        )
        print(f"[{image_index}/{len(image_paths)}] {image_path}: {len(first_round)} first-round targets")

    print("Round 2: selecting high-quality targets and building template library")
    selected = select_template_annotations(image_records, args)
    templates = build_template_library(
        selected,
        output_dir=output_dir,
        save_artifacts=args.save_artifacts,
    )
    drop_internal_masks(image_records, ["first_round"])
    print(f"Template library: {len(templates)} templates")

    print("Round 3: template matching proposals -> SAM3 refinement")
    for image_index, record in enumerate(image_records, start=1):
        image_path = Path(record["image_path"])
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            print(f"Warning: failed to re-read image: {image_path}")
            continue
        candidates = propose_template_candidates(image_bgr, templates, record["first_round"], args)
        template_round = segment_detections(
            sam3,
            image_path=image_path,
            image_bgr=image_bgr,
            detections=candidates,
            source="template_sam3_energy",
            args=args,
        )
        fused = fuse_annotations(
            list(record["first_round"]) + template_round,
            iou_threshold=args.fusion_iou_threshold,
        )
        for annotation in template_round:
            annotation.pop("_mask", None)
        record["template_round"] = template_round
        record["fused"] = fused
        write_preannotations(image_path, image_bgr, fused, output_dir, args)
        print(
            f"[{image_index}/{len(image_records)}] {image_path}: "
            f"{len(candidates)} template candidates, {len(fused)} fused targets"
        )

    if args.save_artifacts:
        summary = {
            "images": [
                {
                    "image_path": record["image_path"],
                    "width": record["width"],
                    "height": record["height"],
                    "first_round_count": len(record["first_round"]),
                    "template_round_count": len(record["template_round"]),
                    "fused_count": len(record["fused"]),
                    "annotations": [public_annotation(item) for item in record["fused"]],
                }
                for record in image_records
            ],
            "templates": [template_to_json(item) for item in templates],
        }
        write_json(output_dir / "summary.json", summary)
    print("Saved JSON pre-annotations next to each input image.")


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
