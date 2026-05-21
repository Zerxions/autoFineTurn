---
name: auto-prelabel-openclaw
description: Run the autoFineTurn OpenClaw pre-labeling workflow for all images in a configured folder: ONNX detection, SAM3 box segmentation, edge-energy boundary refinement, automatic high-quality template library creation, template matching recall for ONNX misses, result fusion, and LabelMe-like JSON pre-annotation output matching the project sample schema. Use when the user asks to auto-label, pre-annotate, schedule the ONNX+SAM3 pipeline, build templates from detections, or configure model paths, image size, classes, thresholds, input folder, and JSON labels by conversation.
---

# Auto Prelabel OpenClaw

Use this skill to turn one natural-language request into the full pre-labeling pipeline:

1. ONNX detection
2. SAM3 box-prompt segmentation
3. edge-energy boundary refinement
4. high-quality target selection and template library generation
5. template matching proposals for ONNX missed objects
6. SAM3 refinement of template proposals
7. class-wise fusion and sample-schema JSON pre-annotation export

## Conversation contract

Required: `--input` image directory. The pipeline recursively scans every supported image under that folder and writes each JSON beside its source image, so any existing subdirectory structure is preserved. A single image path is still accepted for debugging, but normal OpenClaw use should pass a folder.

If the user gives a one-sentence request, infer missing values from project defaults:

When called by an Agent, prefer configuration from the user's natural language and convert it to runtime flags. `default_config.yaml` is only the fallback for values not provided in conversation. Runtime flags override YAML values. Use `--skill-config /path/to/config.yaml` to load a different skill config.

| Setting | Default |
|---|---|
| ONNX config | `autoLabel/configs/onnx_inference.yaml` |
| ONNX model path | value from ONNX config |
| model type | value from ONNX config, usually `yolo26` |
| image size | value from ONNX config, currently `960x544` |
| classes | value from ONNX config |
| device | `cuda` (auto-detect; use `cpu` on CPU-only machines) |
| SAM3 checkpoint | `autoLabel/sam3/models/sam3.pt` |
| label output | next to each input image as `<image_stem>.json` |
| annotation format | `json` |

Ask a short follow-up only when the image folder is missing, or when the user explicitly wants to configure a value but did not provide it. Map conversational values directly to CLI flags:

| User says | CLI flag |
|---|---|
| ONNX 模型路径 / onnx model | `--onnx-model-path` |
| yolo12 / yolo26 | `--model-name` |
| 分辨率 960x544 | `--image-width 960 --image-height 544` |
| 类别 car,person | `--classes car,person` |
| ONNX 置信度 | `--score-threshold` |
| ONNX NMS IoU | `--iou-threshold` |
| SAM3 权重 | `--sam3-checkpoint` |
| SAM3 置信度 | `--sam3-confidence-threshold` |
| 模板数量 | `--template-top-k-per-class` |
| 模板匹配阈值 | `--template-match-threshold` |
| 融合 IoU | `--fusion-iou-threshold` |
| 输出格式 | fixed `--annotation-format json`; labels are written as sample-schema `.json` files |
| GPU / CPU | `--device cuda` or `--device cpu`, default `cuda` |

## Python environment

Run commands after activating the target `autoFineTurn` environment and entering the project root:

```bash
conda activate autoFineTurn
cd <autoFineTurn>
```

## Run command

From anywhere in the project:

```bash
python skills/auto-prelabel-openclaw/scripts/prelabel_pipeline.py \
  --input /path/to/images \
  --onnx-config autoLabel/configs/onnx_inference.yaml \
  --sam3-checkpoint autoLabel/sam3/models/sam3.pt \
  --device cuda \
  --annotation-format json
```

Example with conversational overrides:

```bash
python skills/auto-prelabel-openclaw/scripts/prelabel_pipeline.py \
  --input images/DJI_20241204092138_0001_S_2 \
  --onnx-model-path autoLabel/onnx/models/best.onnx \
  --model-name yolo26 \
  --image-width 960 \
  --image-height 544 \
  --classes Pedestrian,Vehicle,Airliner,Bird,Drone,Fighter,Helicopter,Balloon,Transport,LandingGear \
  --device cuda \
  --annotation-format json
```

Use `--dry-run` before a long run to print resolved configuration and image count without loading SAM3 or running inference.

## Outputs

The script writes:

| Path | Contents |
|---|---|
| `<input image directory>/<image_stem>.json` | LabelMe-like rectangle JSON matching the project sample schema |

By default, no visualization images, TXT labels, template patch files, summary files, or effective config files are written. Template patches are kept in memory for the SAM3 template-matching recall step.
For recursive input folders, labels are written into the same subdirectory as each image; the script does not flatten outputs into the input root.

Only use `--save-artifacts` when explicitly requested for debugging; normal pre-labeling should leave it off so the image folder receives only `.json` labels.

Each shape uses this schema:

```json
{
  "kie_linking": [],
  "label": "class_name",
  "score": 0.87,
  "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
  "group_id": null,
  "description": null,
  "difficult": false,
  "shape_type": "rectangle",
  "flags": {},
  "attributes": {}
}
```

## Implementation notes

- The script imports `autoLabel/onnx/inference.py` for ONNX preprocessing, GPU session creation, and YOLO detector postprocessing.
- The script imports `autoLabel/sam3/infer.py` for `Sam3Inferencer`.
- Template matching uses in-memory template patches to propose missed-object boxes, then sends those boxes through SAM3 and the same edge-energy correction path.
- Fusion is class-wise NMS over first-round and template-round annotations.
- Do not edit the ONNX YAML just to run one request; pass conversational overrides as CLI flags.
