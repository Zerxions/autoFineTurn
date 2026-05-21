from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


SAM3_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = SAM3_ROOT / "models" / "sam3.pt"

if str(SAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(SAM3_ROOT))

from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402


BoxInput = Union[Sequence[float], Mapping[str, Any]]
PointInput = Union[Sequence[float], Mapping[str, Any]]


def _resolve_device(device: str | torch.device | None = None) -> str:
    if device is not None:
        return str(device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def _autocast_context(device: str):
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def _load_image(image: str | Path | Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")
        if image.ndim == 3 and image.shape[2] in {3, 4}:
            return Image.fromarray(image).convert("RGB")
    raise TypeError("image must be a path, PIL.Image.Image, or HWC numpy array")


def _as_bool_label(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "negative", "neg", "no"}
    return bool(value)


def _label_for_index(
    labels: Sequence[Any] | None, index: int, default_label: bool
) -> bool | None:
    if labels is None:
        return None
    return _as_bool_label(labels[index])


def _extract_box(
    item: BoxInput,
    default_label: bool,
    label: bool | None = None,
) -> tuple[list[float], bool]:
    if isinstance(item, Mapping):
        coords = item.get("box", item.get("bbox", item.get("coords")))
        if coords is None:
            raise ValueError("box mapping must contain one of: box, bbox, coords")
        item_label = item.get("label", default_label) if label is None else label
        return [float(v) for v in coords], _as_bool_label(item_label)

    values = list(item)
    if len(values) == 5 and label is None:
        return [float(v) for v in values[:4]], _as_bool_label(values[4])
    if len(values) != 4:
        raise ValueError(f"box must have 4 coordinates, got {len(values)}")
    return [float(v) for v in values], default_label if label is None else label


def _extract_point(
    item: PointInput,
    default_label: bool,
    label: bool | None = None,
) -> tuple[list[float], bool]:
    if isinstance(item, Mapping):
        coords = item.get("point", item.get("xy", item.get("coords")))
        if coords is None:
            raise ValueError("point mapping must contain one of: point, xy, coords")
        item_label = item.get("label", default_label) if label is None else label
        return [float(v) for v in coords[:2]], _as_bool_label(item_label)

    values = list(item)
    if len(values) >= 3 and label is None:
        return [float(values[0]), float(values[1])], _as_bool_label(values[2])
    if len(values) != 2:
        raise ValueError(f"point must have 2 coordinates, got {len(values)}")
    return [float(values[0]), float(values[1])], default_label if label is None else label


def _box_to_normalized_cxcywh(
    box: Sequence[float],
    image_size: tuple[int, int],
    box_format: str,
    normalized: bool,
) -> list[float]:
    width, height = image_size
    if box_format not in {"xyxy", "cxcywh"}:
        raise ValueError("box_format must be either 'xyxy' or 'cxcywh'")

    x0, y0, x1_or_w, y1_or_h = [float(v) for v in box]
    if box_format == "xyxy":
        if not normalized:
            x0, x1_or_w = x0 / width, x1_or_w / width
            y0, y1_or_h = y0 / height, y1_or_h / height
        cx = (x0 + x1_or_w) / 2.0
        cy = (y0 + y1_or_h) / 2.0
        box_w = x1_or_w - x0
        box_h = y1_or_h - y0
    else:
        cx, cy, box_w, box_h = x0, y0, x1_or_w, y1_or_h
        if not normalized:
            cx /= width
            box_w /= width
            cy /= height
            box_h /= height

    return np.clip([cx, cy, box_w, box_h], 0.0, 1.0).astype(np.float32).tolist()


def _box_to_pixel_xyxy(
    box: Sequence[float],
    image_size: tuple[int, int],
    box_format: str,
    normalized: bool,
) -> list[float]:
    width, height = image_size
    if box_format not in {"xyxy", "cxcywh"}:
        raise ValueError("box_format must be either 'xyxy' or 'cxcywh'")

    x0, y0, x1_or_w, y1_or_h = [float(v) for v in box]
    if box_format == "xyxy":
        x1, y1 = x1_or_w, y1_or_h
        if normalized:
            x0, x1 = x0 * width, x1 * width
            y0, y1 = y0 * height, y1 * height
    else:
        cx, cy, box_w, box_h = x0, y0, x1_or_w, y1_or_h
        if normalized:
            cx *= width
            box_w *= width
            cy *= height
            box_h *= height
        x0 = cx - box_w / 2.0
        y0 = cy - box_h / 2.0
        x1 = cx + box_w / 2.0
        y1 = cy + box_h / 2.0

    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    return (
        np.clip([x0, y0, x1, y1], [0, 0, 0, 0], [width, height, width, height])
        .astype(np.float32)
        .tolist()
    )


def _point_to_normalized_xy(
    point: Sequence[float], image_size: tuple[int, int], normalized: bool
) -> list[float]:
    x, y = [float(v) for v in point[:2]]
    if not normalized:
        width, height = image_size
        x /= width
        y /= height
    return np.clip([x, y], 0.0, 1.0).astype(np.float32).tolist()


def _to_cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu() if isinstance(value, torch.Tensor) else value


def _to_cpu_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


def _mask_to_box_xyxy(mask: torch.Tensor, fallback_box: Sequence[float]) -> list[float]:
    if mask.ndim == 3:
        mask = mask[0]
    ys, xs = torch.where(mask.bool())
    if ys.numel() == 0:
        return [float(v) for v in fallback_box]
    return [
        float(xs.min().item()),
        float(ys.min().item()),
        float(xs.max().item()),
        float(ys.max().item()),
    ]


def _prepare_masks_for_visualization(masks: Any) -> torch.Tensor:
    masks = _to_cpu_tensor(masks)
    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    return masks


def _draw_dashed_rectangle(
    draw: ImageDraw.ImageDraw,
    xyxy: Sequence[float],
    color: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    segments = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for start, end in segments:
        sx, sy = start
        ex, ey = end
        length = max(abs(ex - sx), abs(ey - sy))
        if length == 0:
            continue
        for offset in range(0, length, dash * 2):
            ratio0 = offset / length
            ratio1 = min(offset + dash, length) / length
            p0 = (sx + (ex - sx) * ratio0, sy + (ey - sy) * ratio0)
            p1 = (sx + (ex - sx) * ratio1, sy + (ey - sy) * ratio1)
            draw.line([p0, p1], fill=color, width=width)


def save_visualized_result(
    image: str | Path | Image.Image | np.ndarray,
    masks: Any,
    boxes: Any,
    scores: Any,
    output_path: str | Path,
    prompt: str | None = None,
    prompt_boxes: Sequence[BoxInput] | None = None,
    prompt_points: Sequence[PointInput] | None = None,
    box_format: str = "xyxy",
    normalized: bool = False,
    alpha: float = 0.45,
) -> Path:
    """Save a debug image with masks, predicted boxes, scores, and prompts."""
    pil_image = _load_image(image)
    result = pil_image.convert("RGBA")
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default()
    colors = [
        (255, 80, 80),
        (80, 180, 255),
        (80, 220, 140),
        (255, 190, 70),
        (190, 110, 255),
        (255, 105, 180),
    ]

    masks = _prepare_masks_for_visualization(masks)
    boxes = _to_cpu_tensor(boxes)
    scores = _to_cpu_tensor(scores).reshape(-1)
    box_width = max(2, pil_image.width // 300)

    for idx, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        color = colors[idx % len(colors)]

        mask = mask.bool()
        if mask.any():
            mask_img = Image.fromarray(mask.numpy().astype("uint8") * 255, mode="L")
            color_layer = Image.new("RGBA", result.size, (*color, int(255 * alpha)))
            result.alpha_composite(
                Image.composite(color_layer, Image.new("RGBA", result.size), mask_img)
            )

        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        x1 = max(0, min(x1, pil_image.width - 1))
        y1 = max(0, min(y1, pil_image.height - 1))
        x2 = max(0, min(x2, pil_image.width - 1))
        y2 = max(0, min(y2, pil_image.height - 1))

        for offset in range(box_width):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=color,
            )

        label = f"{prompt or 'sam3'} {float(score):.3f}"
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        label_y = max(0, y1 - text_h - 6)
        draw.rectangle(
            [x1, label_y, x1 + text_w + 8, label_y + text_h + 6],
            fill=(*color, 220),
        )
        draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255, 255), font=font)

    prompt_color = (255, 255, 255)
    for item in prompt_boxes or []:
        prompt_box, _ = _extract_box(item, default_label=True)
        if box_format == "cxcywh":
            cx, cy, box_w, box_h = prompt_box
            if normalized:
                cx *= pil_image.width
                box_w *= pil_image.width
                cy *= pil_image.height
                box_h *= pil_image.height
            prompt_box = [
                cx - box_w / 2.0,
                cy - box_h / 2.0,
                cx + box_w / 2.0,
                cy + box_h / 2.0,
            ]
        elif normalized:
            prompt_box = [
                prompt_box[0] * pil_image.width,
                prompt_box[1] * pil_image.height,
                prompt_box[2] * pil_image.width,
                prompt_box[3] * pil_image.height,
            ]
        _draw_dashed_rectangle(draw, prompt_box, prompt_color, width=box_width)

    for item in prompt_points or []:
        point, point_label = _extract_point(item, default_label=True)
        x, y = point[:2]
        if normalized:
            x *= pil_image.width
            y *= pil_image.height
        radius = max(4, pil_image.width // 250)
        color = (80, 255, 120) if point_label else (255, 80, 80)
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            fill=(*color, 230),
            outline=(255, 255, 255, 255),
            width=2,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output_path)
    return output_path


class Sam3Inferencer:
    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        device: str | torch.device | None = None,
        confidence_threshold: float = 0.5,
        processor: Sam3Processor | None = None,
        model: torch.nn.Module | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        if processor is not None:
            self.processor = processor
            self.device = str(processor.device)
            self.processor.set_confidence_threshold(confidence_threshold)
            return

        if model is None:
            model = build_sam3_image_model(
                checkpoint_path=str(checkpoint_path),
                device=self.device,
                enable_inst_interactivity=True,
            )
        self.processor = Sam3Processor(
            model,
            device=self.device,
            confidence_threshold=confidence_threshold,
        )

    def _ensure_text_or_visual_prompt(
        self, state: dict[str, Any], text_concept: str | None
    ) -> None:
        if "language_features" in state["backbone_out"]:
            return
        prompt = text_concept or "visual"
        text_outputs = self.processor.model.backbone.forward_text(
            [prompt], device=self.processor.device
        )
        state["backbone_out"].update(text_outputs)

    def _add_point_prompts(
        self,
        state: dict[str, Any],
        points: Sequence[tuple[list[float], bool]],
    ) -> dict[str, Any]:
        if not points:
            return state
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.processor.model._get_dummy_prompt()

        coords = torch.tensor(
            [point for point, _ in points],
            device=self.processor.device,
            dtype=torch.float32,
        ).view(-1, 1, 2)
        labels = torch.tensor(
            [label for _, label in points],
            device=self.processor.device,
            dtype=torch.long,
        ).view(-1, 1)
        state["geometric_prompt"].append_points(coords, labels)
        return self.processor._forward_grounding(state)

    def _segment_box_prompts(
        self,
        state: dict[str, Any],
        boxes: Sequence[list[float]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not boxes:
            device = torch.device(self.processor.device)
            return (
                torch.empty(
                    (0, 1, state["original_height"], state["original_width"]),
                    device=device,
                    dtype=torch.bool,
                ),
                torch.empty((0, 4), device=device, dtype=torch.float32),
                torch.empty((0,), device=device, dtype=torch.float32),
            )

        if self.processor.model.inst_interactive_predictor is None:
            raise RuntimeError(
                "box prompts require SAM3 instance interactivity; build the model with "
                "enable_inst_interactivity=True"
            )

        masks_out: list[torch.Tensor] = []
        boxes_out: list[torch.Tensor] = []
        scores_out: list[torch.Tensor] = []
        device = torch.device(self.processor.device)

        for box in boxes:
            masks_np, scores_np, _ = self.processor.model.predict_inst(
                state,
                box=np.asarray(box, dtype=np.float32),
                multimask_output=False,
                return_logits=False,
                normalize_coords=True,
            )
            masks = torch.as_tensor(
                masks_np, device=device, dtype=torch.bool
            ).unsqueeze(1)
            scores = torch.as_tensor(
                scores_np, device=device, dtype=torch.float32
            ).reshape(-1)
            pred_boxes = torch.as_tensor(
                [_mask_to_box_xyxy(mask, box) for mask in masks],
                device=device,
                dtype=torch.float32,
            )

            masks_out.append(masks)
            boxes_out.append(pred_boxes)
            scores_out.append(scores)

        return (
            torch.cat(masks_out, dim=0),
            torch.cat(boxes_out, dim=0),
            torch.cat(scores_out, dim=0),
        )

    def segment(
        self,
        image: str | Path | Image.Image | np.ndarray,
        text_concept: str | None = None,
        exemplars: Sequence[BoxInput] | None = None,
        boxes: Sequence[BoxInput] | None = None,
        points: Sequence[PointInput] | None = None,
        exemplar_labels: Sequence[Any] | None = None,
        point_labels: Sequence[Any] | None = None,
        box_format: str = "xyxy",
        normalized: bool = False,
        return_cpu: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pil_image = _load_image(image)
        image_size = pil_image.size
        text_concept = text_concept.strip() if text_concept else None

        exemplar_items = list(exemplars or [])
        box_items = list(boxes or [])
        point_items = list(points or [])
        if not text_concept and not exemplar_items and not box_items and not point_items:
            raise ValueError("at least one prompt is required")

        exemplar_prompt_boxes: list[tuple[list[float], bool]] = []
        for idx, item in enumerate(exemplar_items):
            label = _label_for_index(exemplar_labels, idx, True)
            box, box_label = _extract_box(item, default_label=True, label=label)
            exemplar_prompt_boxes.append(
                (
                    _box_to_normalized_cxcywh(box, image_size, box_format, normalized),
                    box_label,
                )
            )

        instance_boxes: list[list[float]] = []
        for item in box_items:
            box, _ = _extract_box(item, default_label=True, label=True)
            instance_boxes.append(
                _box_to_pixel_xyxy(box, image_size, box_format, normalized)
            )

        prompt_points: list[tuple[list[float], bool]] = []
        for idx, item in enumerate(point_items):
            label = _label_for_index(point_labels, idx, True)
            point, point_label = _extract_point(item, default_label=True, label=label)
            prompt_points.append(
                (
                    _point_to_normalized_xy(point, image_size, normalized),
                    point_label,
                )
            )

        with _autocast_context(self.device), torch.inference_mode():
            state = self.processor.set_image(pil_image)

            if text_concept:
                state = self.processor.set_text_prompt(text_concept, state)

            for box, label in exemplar_prompt_boxes:
                state = self.processor.add_geometric_prompt(box, label, state)

            if prompt_points:
                self._ensure_text_or_visual_prompt(state, text_concept)
                state = self._add_point_prompts(state, prompt_points)

            output_parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            if "masks" in state:
                output_parts.append((state["masks"], state["boxes"], state["scores"]))
            if instance_boxes:
                output_parts.append(self._segment_box_prompts(state, instance_boxes))

        masks = torch.cat([part[0] for part in output_parts], dim=0)
        boxes_out = torch.cat([part[1] for part in output_parts], dim=0)
        scores = torch.cat([part[2] for part in output_parts], dim=0)
        if return_cpu:
            return _to_cpu(masks), _to_cpu(boxes_out), _to_cpu(scores)
        return masks, boxes_out, scores


def infer_sam3(
    image: str | Path | Image.Image | np.ndarray,
    text_concept: str | None = None,
    exemplars: Sequence[BoxInput] | None = None,
    boxes: Sequence[BoxInput] | None = None,
    points: Sequence[PointInput] | None = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device | None = None,
    confidence_threshold: float = 0.5,
    exemplar_labels: Sequence[Any] | None = None,
    point_labels: Sequence[Any] | None = None,
    box_format: str = "xyxy",
    normalized: bool = False,
    return_cpu: bool = True,
    inferencer: Sam3Inferencer | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    runner = inferencer or Sam3Inferencer(
        checkpoint_path=checkpoint_path,
        device=device,
        confidence_threshold=confidence_threshold,
    )
    return runner.segment(
        image=image,
        text_concept=text_concept,
        exemplars=exemplars,
        boxes=boxes,
        points=points,
        exemplar_labels=exemplar_labels,
        point_labels=point_labels,
        box_format=box_format,
        normalized=normalized,
        return_cpu=return_cpu,
    )

# masks, boxes, scores = infer_sam3(
#     image="/path/to/image.jpg",
#     text_concept="car",
#     boxes=[[90, 110, 230, 280]],
# )

if __name__ == "__main__":
    IMAGE_PATH = "/home/zrx/project/autoFineTurn/images/DJI_20241204092138_0001_S_2/1425.jpg"
    DEBUG_BOXES = [[90, 110, 230, 280]]
    DEBUG_POINTS = []
    DEBUG_PROMPT = "uav"

    sam3 = Sam3Inferencer(
        checkpoint_path="/home/zrx/project/autoFineTurn/autoLabel/sam3/models/sam3.pt"
    )

    masks, boxes, scores = sam3.segment(
        image=IMAGE_PATH,
        # text_concept=DEBUG_PROMPT,
        exemplars=[[100, 120, 220, 260]],  # 正样本示例框，默认 xyxy 像素坐标
        # boxes=DEBUG_BOXES,
        # points=DEBUG_POINTS,
        # points=[[150, 180, 1]],  # [x, y, label]，1 正点，0 负点
    )

    # debug_output = Path(IMAGE_PATH).with_name(f"{Path(IMAGE_PATH).stem}_sam3_debug.jpg")
    # save_visualized_result(
    #     image=IMAGE_PATH,
    #     masks=masks,
    #     boxes=boxes,
    #     scores=scores,
    #     output_path=debug_output,
    #     prompt=DEBUG_PROMPT,
    #     prompt_boxes=DEBUG_BOXES,
    #     prompt_points=DEBUG_POINTS,
    # )
    # print(f"Saved visualization to: {debug_output}")
