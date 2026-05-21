from pathlib import Path

import torch
#################################### For Image ####################################
from PIL import Image, ImageDraw, ImageFont
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


IMAGE_PATH = Path(
    "/home/zrx/project/autoFineTurn/images/DJI_20241204092138_0001_S_2/000000.jpg"
)
PROMPT = "car"
OUTPUT_PATH = IMAGE_PATH.with_name(f"{IMAGE_PATH.stem}_sam3_{PROMPT}.jpg")


def setup_torch_precision():
    """Match the precision setup used by the official SAM3 inference examples."""
    if not torch.cuda.is_available():
        return None

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    autocast_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    autocast_context = torch.autocast("cuda", dtype=autocast_dtype)
    autocast_context.__enter__()
    return autocast_context


_AUTOCAST_CONTEXT = setup_torch_precision()


def _to_cpu_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return torch.as_tensor(value)


def save_visualized_result(image, masks, boxes, scores, output_path, alpha=0.45):
    """Save image with SAM3 masks, boxes, and confidence scores."""
    result = image.convert("RGBA")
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

    masks = _to_cpu_tensor(masks)
    boxes = _to_cpu_tensor(boxes)
    scores = _to_cpu_tensor(scores)

    if masks.ndim == 4:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)

    box_width = max(2, image.width // 300)

    for idx, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
        color = colors[idx % len(colors)]

        mask = mask.bool()
        if mask.any():
            mask_img = Image.fromarray((mask.numpy().astype("uint8") * 255), mode="L")
            color_layer = Image.new(
                "RGBA", result.size, (*color, int(255 * alpha))
            )
            result.alpha_composite(
                Image.composite(color_layer, Image.new("RGBA", result.size), mask_img)
            )

        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        x1 = max(0, min(x1, image.width - 1))
        y1 = max(0, min(y1, image.height - 1))
        x2 = max(0, min(x2, image.width - 1))
        y2 = max(0, min(y2, image.height - 1))

        for offset in range(box_width):
            draw.rectangle(
                [x1 - offset, y1 - offset, x2 + offset, y2 + offset],
                outline=color,
            )

        label = f"{PROMPT} {float(score):.3f}"
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        label_y = max(0, y1 - text_h - 6)
        draw.rectangle(
            [x1, label_y, x1 + text_w + 8, label_y + text_h + 6],
            fill=(*color, 220),
        )
        draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255, 255), font=font)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output_path)
    print(f"Saved visualization to: {output_path}")


# Load the model
model = build_sam3_image_model(checkpoint_path="models/sam3.pt")
processor = Sam3Processor(model)
# Load an image
image = Image.open(IMAGE_PATH)
inference_state = processor.set_image(image)
# Prompt the model with text
output = processor.set_text_prompt(state=inference_state, prompt=PROMPT)

# Get the masks, bounding boxes, and scores
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
save_visualized_result(image, masks, boxes, scores, OUTPUT_PATH)

#################################### For Video ####################################

# from sam3.model_builder import build_sam3_video_predictor

# video_predictor = build_sam3_video_predictor()
# video_path = "<YOUR_VIDEO_PATH>" # a JPEG folder or an MP4 video file
# # Start a session
# response = video_predictor.handle_request(
#     request=dict(
#         type="start_session",
#         resource_path=video_path,
#     )
# )
# response = video_predictor.handle_request(
#     request=dict(
#         type="add_prompt",
#         session_id=response["session_id"],
#         frame_index=0, # Arbitrary frame index
#         text="<YOUR_TEXT_PROMPT>",
#     )
# )
# output = response["outputs"]
