---
name: ultralytics-trainer
description: Run Ultralytics YOLO training through the Python API style `model = YOLO(...); model.train(...)` from a YAML-configured dataset/model setup, choose batch size adaptively from GPU memory, model size, task type, and image resolution, stream training output, monitor results.csv for validation mAP improvements, and report each new best mAP back to the conversation. Use when the user asks to train an Ultralytics model, start YOLO training, auto-select batch size, monitor mAP, or notify when mAP improves.
---

# Ultralytics Trainer

Use this skill to start Ultralytics training through the Python API and watch for validation mAP improvements.

## Python environment

Run commands after activating the target `autoFineTurn` environment and entering the project root:

```bash
conda activate autoFineTurn
cd <autoFineTurn>
```

## Command

When called by an Agent, prefer configuration from the user's natural language and convert it to command-line flags. `default_config.yaml` is only the fallback for values not provided in conversation. Command-line flags override YAML values.

```bash
python skills/ultralytics-trainer/scripts/train_ultralytics.py
```

Preview the exact Python API call without training:

```bash
python skills/ultralytics-trainer/scripts/train_ultralytics.py --dry-run
```

Example with common overrides:

```bash
python skills/ultralytics-trainer/scripts/train_ultralytics.py \
  --data datasets/yolo_dataset/data.yaml \
  --model yolo26n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch auto \
  --device 0
```

## Defaults

| Setting | Default |
|---|---|
| data yaml | `datasets/yolo_dataset/data.yaml` |
| model | `yolo26n.pt` |
| task | `detect` |
| epochs | `100` |
| image size | `640` |
| batch | `auto` |
| device | `0` |
| adaptive batch | enabled, max `64`, memory fraction `0.8` |
| runs root | `runs/ultralytics` |
| run name | `autoFineTurn` |
| monitor metric | auto, prefers `metrics/mAP50-95(B)` |

## Options

| Need | Flag |
|---|---|
| skill config | `--config /path/default_config.yaml` |
| dataset yaml | `--data /path/data.yaml` |
| model weights/config | `--model yolo26n.pt` or `--model /path/best.pt` |
| task type | `--task detect`, `segment`, `obb`, `pose`, or `classify` |
| training length | `--epochs 200` |
| image size | `--imgsz 960` |
| batch size | `--batch auto` or `--batch 8` |
| disable adaptive batch | `--no-adaptive-batch` |
| manual GPU memory | `--gpu-memory-gb 24` |
| model size profile | `--model-size-profile n`, `s`, `m`, `l`, `x`, or `unknown` |
| adaptive batch limits | `--adaptive-batch-min 1 --adaptive-batch-max 64` |
| device | `--device 0` or `--device cpu` |
| run location | `--project /path/runs --name exp01` |
| resume | `--resume` |
| choose metric | `--monitor-metric metrics/mAP50-95(B)` |
| improvement threshold | `--min-delta 0.001` |
| extra Ultralytics arg | repeat `--extra-arg key=value` |
| preview command | `--dry-run` |

## mAP Reporting

- The wrapper imports `YOLO` from `ultralytics`, constructs `model = YOLO(model_path)`, and calls `model.train(...)`.
- It polls `results.csv` under the configured `project` directory.
- When the monitored mAP value improves, it prints a line like:

```text
[MAP_IMPROVED] epoch=12 metric=metrics/mAP50-95(B) value=0.42831 previous=0.40122 run=/path/to/run best=/path/to/run/weights/best.pt
```

When using Codex to run training, keep the process session open and relay every `[MAP_IMPROVED]` line to the user immediately in the conversation.

## Adaptive Batch

- `batch: auto` is the default. If the user passes a number such as `--batch 8`, that exact value is used.
- The wrapper estimates batch from available GPU memory, `--model`, `--task`, `--imgsz`, and AMP state, then passes a concrete `batch=N` to Ultralytics.
- GPU memory is read with `nvidia-smi` for the selected `--device`; if unavailable, `adaptive_batch_fallback` is used.
- Model size is inferred from names like `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, `yolo26l.pt`, or `yolo26x.pt`. For custom names like `best.pt`, pass `--model-size-profile s` or another size.
- Use `--gpu-memory-gb 24` to override detected available memory, useful when scheduling on a known GPU.
- Every run prints an `[AUTO_BATCH]` line before training so the selected batch is visible in the conversation and logs.

## Notes

- The Python environment used to run this script must be able to `import ultralytics`. The `sam3` conda environment includes ultralytics.
- `data.yaml` should point at YOLO-format `images/train` and `images/val` folders. The dataset splitter skill already writes this format.
- `monitor_metric: auto` checks common Ultralytics mAP columns and prefers mAP50-95 over mAP50.
