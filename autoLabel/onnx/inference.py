from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ONNX_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ONNX_DIR.parents[1]
MODEL_DIR = ONNX_DIR / "models"
DEFAULT_OUTPUT_DIR = ONNX_DIR / "output"
SUPPORTED_MODELS = {"yolo12", "yolo26"}


@dataclass(frozen=True)
class LetterboxInfo:
    scale: float
    pad_x: float
    pad_y: float
    original_width: int
    original_height: int
    input_width: int
    input_height: int


def load_config(config_path: str | Path) -> dict[str, Any]:
    resolved_config_path = Path(config_path).expanduser().resolve()
    with open(resolved_config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    config["_config_dir"] = str(resolved_config_path.parent)
    return config


def collect_images(input_path: str | Path) -> list[Path]:
    path = Path(input_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"Input path does not exist: {path}")


def resolve_model_path(config: dict[str, Any]) -> Path:
    model_name = str(config["model_name"]).lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name: {model_name}. Choose one of: {sorted(SUPPORTED_MODELS)}"
        )
    if config.get("model_path"):
        model_path = Path(config["model_path"]).expanduser()
        if model_path.is_absolute():
            return model_path

        candidates = [
            PROJECT_ROOT / model_path,
            Path(str(config.get("_config_dir", ""))) / model_path,
            ONNX_DIR / model_path,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return PROJECT_ROOT / model_path
    return MODEL_DIR / f"{model_name}.onnx"


def create_session(config: dict[str, Any]) -> ort.InferenceSession:
    model_path = resolve_model_path(config)
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model does not exist: {model_path}")

    available_providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available_providers:
        raise RuntimeError(
            "onnxruntime-gpu is required, but CUDAExecutionProvider is unavailable. "
            f"Available providers: {available_providers}"
        )

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1

    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    active_providers = session.get_providers()
    if "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            "CUDAExecutionProvider is installed but was not activated for this model. "
            f"Active providers: {active_providers}"
        )
    return session


def resolve_input_name(session: ort.InferenceSession) -> str:
    return session.get_inputs()[0].name


def letterbox_image(
    image: np.ndarray, target_width: int, target_height: int
) -> tuple[np.ndarray, LetterboxInfo]:
    original_height, original_width = image.shape[:2]
    scale = min(target_width / original_width, target_height / original_height)
    resized_width = int(round(original_width * scale))
    resized_height = int(round(original_height * scale))

    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_height, target_width, 3), 114, dtype=np.uint8)
    pad_x = (target_width - resized_width) / 2
    pad_y = (target_height - resized_height) / 2
    left = int(round(pad_x - 0.1))
    top = int(round(pad_y - 0.1))
    canvas[top : top + resized_height, left : left + resized_width] = resized

    return canvas, LetterboxInfo(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        original_width=original_width,
        original_height=original_height,
        input_width=target_width,
        input_height=target_height,
    )


def preprocess_image(
    image_path: str | Path, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, LetterboxInfo]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    size_config = config["image_size"]
    target_width = int(size_config["width"])
    target_height = int(size_config["height"])

    resized, info = letterbox_image(image, target_width, target_height)

    model_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = model_image.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...].astype(np.float32)
    return image, tensor, info


def run_onnx(
    session: ort.InferenceSession,
    input_tensor: np.ndarray,
    input_name: str,
    output_names: list[str] | None = None,
) -> list[np.ndarray]:
    outputs = session.run(output_names, {input_name: input_tensor})
    return [np.asarray(output) for output in outputs]


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    converted = boxes.copy()
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return converted


def scale_boxes_to_original(boxes: np.ndarray, info: LetterboxInfo, letterbox: bool) -> np.ndarray:
    scaled = boxes.copy()
    if letterbox:
        scaled[:, [0, 2]] = (scaled[:, [0, 2]] - info.pad_x) / info.scale
        scaled[:, [1, 3]] = (scaled[:, [1, 3]] - info.pad_y) / info.scale
    else:
        scaled[:, [0, 2]] *= info.original_width / info.input_width
        scaled[:, [1, 3]] *= info.original_height / info.input_height

    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0, info.original_width - 1)
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0, info.original_height - 1)
    return scaled


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[current], x1[order[1:]])
        yy1 = np.maximum(y1[current], y1[order[1:]])
        xx2 = np.minimum(x2[current], x2[order[1:]])
        yy2 = np.minimum(y2[current], y2[order[1:]])

        inter_width = np.maximum(0, xx2 - xx1)
        inter_height = np.maximum(0, yy2 - yy1)
        intersection = inter_width * inter_height
        union = areas[current] + areas[order[1:]] - intersection
        iou = intersection / np.maximum(union, 1e-6)
        order = order[1:][iou <= iou_threshold]

    return keep


def normalize_prediction_shape(prediction: np.ndarray, num_classes: int) -> np.ndarray:
    original_shape = prediction.shape
    if prediction.ndim == 3 and prediction.shape[0] == 1:
        prediction = prediction[0]
    elif prediction.ndim == 1:
        prediction = prediction[None, :]
    if prediction.ndim != 2:
        raise ValueError(f"Unsupported detection output shape: {original_shape}")

    if prediction.shape[0] < prediction.shape[1] and prediction.shape[0] in {
        6,
        num_classes + 4,
        num_classes + 5,
    }:
        prediction = prediction.T

    if prediction.shape[1] < 5:
        raise ValueError(f"Detection output needs at least 5 columns, got {prediction.shape}")
    return prediction


def build_detection_results(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    config: dict[str, Any],
    info: LetterboxInfo,
    box_format: str,
    apply_nms: bool = True,
) -> list[dict[str, Any]]:
    classes = config.get("classes", [])
    score_threshold = float(config.get("score_threshold", 0.25))
    iou_threshold = float(config.get("iou_threshold", 0.45))

    boxes = boxes.astype(np.float32, copy=True)
    scores = scores.astype(np.float32, copy=False)
    class_ids = np.asarray(class_ids)

    keep = (
        (scores >= score_threshold)
        & np.isfinite(scores)
        & np.isfinite(boxes).all(axis=1)
        & np.isfinite(class_ids)
    )
    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep].astype(np.int64, copy=False)
    if len(boxes) == 0:
        return []

    if np.nanmax(boxes) <= 1.5:
        boxes[:, [0, 2]] *= info.input_width
        boxes[:, [1, 3]] *= info.input_height

    if box_format == "xywh":
        boxes = xywh_to_xyxy(boxes)
    elif box_format != "xyxy":
        raise ValueError(f"Unsupported box_format: {box_format}")

    x1 = np.minimum(boxes[:, 0], boxes[:, 2])
    y1 = np.minimum(boxes[:, 1], boxes[:, 3])
    x2 = np.maximum(boxes[:, 0], boxes[:, 2])
    y2 = np.maximum(boxes[:, 1], boxes[:, 3])
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

    boxes = scale_boxes_to_original(boxes, info, letterbox=True)

    valid_boxes = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes = boxes[valid_boxes]
    scores = scores[valid_boxes]
    class_ids = class_ids[valid_boxes]
    if len(boxes) == 0:
        return []

    if apply_nms:
        final_indices: list[int] = []
        for class_id in sorted(set(class_ids.tolist())):
            class_indices = np.where(class_ids == class_id)[0]
            kept_for_class = nms(boxes[class_indices], scores[class_indices], iou_threshold)
            final_indices.extend(class_indices[i] for i in kept_for_class)
    else:
        final_indices = list(range(len(boxes)))

    final_indices = sorted(final_indices, key=lambda idx: float(scores[idx]), reverse=True)
    results = []
    for idx in final_indices:
        class_id = int(class_ids[idx])
        class_name = classes[class_id] if 0 <= class_id < len(classes) else str(class_id)
        results.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "score": float(scores[idx]),
                "box": [float(v) for v in boxes[idx].tolist()],
            }
        )
    return results


def postprocess_yolo12(
    outputs: list[np.ndarray],
    config: dict[str, Any],
    info: LetterboxInfo,
) -> list[dict[str, Any]]:
    classes = config.get("classes", [])
    prediction = normalize_prediction_shape(outputs[0], len(classes))
    expected_columns = 4 + len(classes)
    if prediction.shape[1] != expected_columns:
        raise ValueError(
            "yolo12 output should be [x, y, w, h, class_scores...] "
            f"with {expected_columns} columns, got {prediction.shape}"
        )

    boxes = prediction[:, :4].astype(np.float32)
    class_scores = prediction[:, 4:].astype(np.float32)
    class_ids = np.argmax(class_scores, axis=1).astype(np.int64)
    scores = class_scores[np.arange(len(prediction)), class_ids]
    return build_detection_results(
        boxes,
        scores,
        class_ids,
        config,
        info,
        box_format="xywh",
        apply_nms=True,
    )


def postprocess_yolo26(
    outputs: list[np.ndarray],
    config: dict[str, Any],
    info: LetterboxInfo,
) -> list[dict[str, Any]]:
    classes = config.get("classes", [])
    prediction = normalize_prediction_shape(outputs[0], len(classes))

    if prediction.shape[1] == 6:
        boxes = prediction[:, :4].astype(np.float32)
        scores = prediction[:, 4].astype(np.float32)
        class_ids = np.rint(prediction[:, 5]).astype(np.int64)
        return build_detection_results(
            boxes,
            scores,
            class_ids,
            config,
            info,
            box_format="xyxy",
            apply_nms=False,
        )

    legacy_columns = 5 + len(classes)
    if prediction.shape[1] == legacy_columns:
        boxes = prediction[:, :4].astype(np.float32)
        objectness = prediction[:, 4].astype(np.float32)
        class_scores = prediction[:, 5:].astype(np.float32)
        class_ids = np.argmax(class_scores, axis=1).astype(np.int64)
        scores = objectness * class_scores[np.arange(len(prediction)), class_ids]
        return build_detection_results(
            boxes,
            scores,
            class_ids,
            config,
            info,
            box_format="xywh",
            apply_nms=True,
        )

    raise ValueError(
        "yolo26 output should be end-to-end [x1, y1, x2, y2, score, class_id] "
        f"with 6 columns, got {prediction.shape}. Legacy raw output with "
        f"{legacy_columns} columns is also supported."
    )


def postprocess_outputs(
    outputs: list[np.ndarray],
    config: dict[str, Any],
    info: LetterboxInfo,
) -> list[dict[str, Any]]:
    model_name = str(config["model_name"]).lower()
    if model_name == "yolo12":
        return postprocess_yolo12(outputs, config, info)
    if model_name == "yolo26":
        return postprocess_yolo26(outputs, config, info)
    raise ValueError(f"Unsupported model_name: {model_name}")


def draw_detections(
    image: np.ndarray,
    detections: list[dict[str, Any]],
    output_path: str | Path,
    line_width: int = 2,
) -> None:
    canvas = image.copy()
    for detection in detections:
        if "box" not in detection:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in detection["box"]]
        label = f'{detection["class_name"]} {detection["score"]:.3f}'
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 120), line_width)
        text_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        text_y = max(y1, text_size[1] + baseline)
        cv2.rectangle(
            canvas,
            (x1, text_y - text_size[1] - baseline),
            (x1 + text_size[0] + 4, text_y + baseline),
            (0, 220, 120),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 2, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), canvas)


def save_results(results: list[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def infer_image(
    image_path: str | Path,
    session: ort.InferenceSession,
    config: dict[str, Any],
    input_name: str,
) -> dict[str, Any]:
    image, input_tensor, info = preprocess_image(image_path, config)
    outputs = run_onnx(session, input_tensor, input_name)
    predictions = postprocess_outputs(outputs, config, info)
    return {"image_path": str(image_path), "predictions": predictions, "image": image}


def infer_path(
    input_path: str | Path,
    config: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    save_visualization: bool = False,
) -> list[dict[str, Any]]:
    session = create_session(config)
    input_name = resolve_input_name(session)
    image_paths = collect_images(input_path)
    output_dir = Path(output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    all_results = []
    for image_path in image_paths:
        result = infer_image(image_path, session, config, input_name)
        image = result.pop("image")
        all_results.append(result)

        result_json = output_dir / f"{Path(image_path).stem}.json"
        save_results(result, result_json)

        if save_visualization:
            visual_path = output_dir / f"{Path(image_path).stem}_vis.jpg"
            draw_detections(image, result["predictions"], visual_path)

        print(f"{image_path}: {len(result['predictions'])} predictions")

    summary_path = output_dir / "summary.json"
    save_results(all_results, summary_path)
    print(f"Saved results to: {output_dir}")
    return all_results


def validate_config(config: dict[str, Any]) -> None:
    required_keys = ["model_name", "model_path", "image_size", "classes"]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise KeyError(f"Missing config keys: {missing}")
    model_name = str(config["model_name"]).lower()
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name: {model_name}. Choose one of: {sorted(SUPPORTED_MODELS)}"
        )
    for key in ["width", "height"]:
        if key not in config["image_size"]:
            raise KeyError(f"Missing image_size.{key}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ONNX Runtime GPU image inference.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "autoLabel" / "configs" / "onnx_inference.yaml"),
        help="Path to yaml config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate config and print ONNX Runtime providers.",
    )
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "images"),
        help="Image file or image directory to run inference on.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for JSON results and optional visualization images.",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Save visualization images with boxes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    validate_config(config)

    if args.dry_run:
        print(f"Config OK: {args.config}")
        print(f"Model path: {resolve_model_path(config)}")
        print(f"ONNX Runtime providers: {ort.get_available_providers()}")
        return

    if not args.input:
        raise ValueError("--input is required when not using --dry-run")
    infer_path(args.input, config, args.output_dir, args.save_vis)


if __name__ == "__main__":
    main()
