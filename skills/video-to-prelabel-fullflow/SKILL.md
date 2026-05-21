---
name: video-to-prelabel-fullflow
description: Run the complete autoFineTurn video-to-annotation workflow by composing the local video-frame-extractor, auto-prelabel-openclaw, and x-anylabeling-auto-yolo skills: recursively extract frames from videos while preserving the source video folder structure, generate ONNX+SAM3 JSON pre-labels beside the frames, open X-AnyLabeling for review with those labels loaded, and export YOLO .txt labels beside the images when the UI closes. Use when the user asks for one-command scheduling from videos to completed pre-labels, video frame extraction plus auto-labeling, or video dataset preparation with optional manual review and YOLO export.
---

# Video To Prelabel Fullflow

Use this skill for the whole chain:

1. Extract frames from every video under a source folder.
2. Run ONNX detection, SAM3 segmentation, energy boundary correction, template recall, and JSON pre-label export on the extracted frames.
3. Open X-AnyLabeling with the extracted images and same-folder JSON labels already loaded.
4. After the UI closes, export YOLO `.txt` labels next to each image.

## Python environment

Run commands after activating the target `autoFineTurn` environment and entering the project root:

```bash
conda activate autoFineTurn
cd <autoFineTurn>
```

## Command

When called by an Agent, prefer configuration from the user's natural language and convert it to command-line flags. `default_config.yaml` is only the fallback for values not provided in conversation. Command-line flags override YAML values. Use `--config /path/to/config.yaml` to load another fullflow config.

```bash
python skills/video-to-prelabel-fullflow/scripts/video_to_prelabel.py \
  --videos /path/to/videos \
  --frames-output images \
  --classes car
```

With model and image-size overrides:

```bash
python skills/video-to-prelabel-fullflow/scripts/video_to_prelabel.py \
  --videos /path/to/videos \
  --frame-step 100 \
  --frame-workers 2 \
  --frames-output images \
  --onnx-model-path autoLabel/onnx/models/best.onnx \
  --model-name yolo26 \
  --image-width 960 \
  --image-height 544 \
  --classes Pedestrian,Vehicle,Airliner,Bird,Drone,Fighter,Helicopter,Balloon,Transport,LandingGear \
  --device cuda
```

Use `--dry-run` first to print all three child commands without running extraction, inference, or UI.

## Defaults

| Setting | Default |
|---|---|
| video input folder | `videos` |
| frame output root | `images` |
| frame output structure | preserve the source video folder tree |
| frame sampling | `--frame-step 100` |
| frame workers | `--frame-workers 1` |
| ONNX config | `autoLabel/configs/onnx_inference.yaml` |
| SAM3 checkpoint | `autoLabel/sam3/models/sam3.pt` |
| JSON pre-label output | beside each extracted frame |
| X-AnyLabeling review | enabled by default |
| YOLO export | beside each extracted frame after UI closes |

## Options

| Need | Flag |
|---|---|
| skill config | `--config /path/default_config.yaml` |
| video folder | `--videos /path/to/videos`, default from YAML |
| preserve video folder tree | default `--preserve-video-structure`; use `--flat-frame-output` for old flat layout |
| existing extracted frames | `--skip-extract --frames-output /path/to/images` |
| stop after JSON pre-labels | `--skip-review` |
| class order | `--classes car,truck` or `--classes /path/classes.txt` |
| ONNX model | `--onnx-model-path /path/model.onnx` |
| detector type | `--model-name yolo26` |
| model input size | `--image-width 960 --image-height 544` |
| ONNX thresholds | `--score-threshold 0.25 --iou-threshold 0.45` |
| SAM3 device | `--device cuda` or `--device cpu` |
| YOLO export mode | `--yolo-mode detect` |
| create empty YOLO files | `--no-skip-empty-files` |

## Output Layout

Frame extraction preserves the relative video source tree, then creates one frame folder per video. For example:

```text
videos/
├── day01/
│   └── video_01.mp4
└── day02/camera_a/
    └── video_02.mp4
```

becomes:

```text
images/
├── day01/
│   └── video_01/
│       ├── 000000.jpg
│       ├── 000000.json
│       ├── 000000.txt
│       └── ...
└── day02/camera_a/
    └── video_02/
        ├── 000000.jpg
        ├── 000000.json
        ├── 000000.txt
        └── ...
```

Add `--flat-frame-output` only when the previous flat layout is needed.

## Component Skills

- `video-frame-extractor`: extracts sampled frames from videos.
- `auto-prelabel-openclaw`: writes LabelMe-like JSON pre-labels beside images.
- `x-anylabeling-auto-yolo`: opens X-AnyLabeling and exports YOLO `.txt` files after the UI closes.

For stable YOLO class IDs, pass an explicit `--classes` order. If omitted, X-AnyLabeling export infers classes from the JSON labels.
