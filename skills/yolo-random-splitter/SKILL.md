---
name: yolo-random-splitter
description: Randomly split a configured image directory with same-name YOLO .txt labels into train and validation sets, move or copy them into a YOLO-readable dataset directory with a date batch directory under train/val, preserve relative subdirectories by default, read class names from ONNX inference YAML by default, clean original source image subdirectories after move, and write data.yaml. Use when the user asks to divide images into training/validation sets, prepare a YOLO dataset, move pre-labeled images and labels into YOLO format, organize dataset batches by date, or clear the original image folders for new incoming images.
---

# YOLO Random Splitter

Use this skill to convert a folder of images plus same-name YOLO `.txt` labels into a YOLO dataset:

```text
output/
├── images/
│   ├── train/20260520/
│   └── val/20260520/
├── labels/
│   ├── train/20260520/
│   └── val/20260520/
└── data.yaml
```

## Python environment

Run commands after activating the target `autoFineTurn` environment and entering the project root:

```bash
conda activate autoFineTurn
cd <autoFineTurn>
```

## Command

When called by an Agent, prefer configuration from the user's natural language and convert it to command-line flags. `default_config.yaml` is only the fallback for values not provided in conversation. Command-line flags override YAML values.

```bash
python skills/yolo-random-splitter/scripts/split_yolo_dataset.py
```

With explicit paths. Class names are read from `autoLabel/configs/onnx_inference.yaml` by default:

```bash
python skills/yolo-random-splitter/scripts/split_yolo_dataset.py \
  --input images \
  --output datasets/yolo_dataset \
  --train-ratio 0.8
```

Use `--dry-run` before moving files to preview counts and paths.

## Defaults

| Setting | Default |
|---|---|
| input folder | `images` |
| output folder | `datasets/yolo_dataset` |
| split ratio | `train_ratio: 0.7` |
| random seed | `42` |
| operation | `move` |
| preserve subdirectories | `true` |
| missing label policy | `create_empty` |
| clean source image directories | `true` after move |
| date batch directory | auto, current date as `YYYYMMDD` |
| class source | `autoLabel/configs/onnx_inference.yaml` |
| data yaml | `output/data.yaml` |

## Options

| Need | Flag |
|---|---|
| skill config | `--config /path/default_config.yaml` |
| source image folder | `--input /path/to/images` |
| YOLO dataset output | `--output /path/to/dataset` |
| train split ratio | `--train-ratio 0.8` |
| reproducible split | `--seed 123` |
| copy instead of move | `--copy` |
| move files | `--move` |
| preserve subfolders | default `--preserve-relative-paths` |
| flatten into train/val | `--flat` |
| class order override | `--classes car,truck` or `--classes /path/classes.txt` |
| class source file | `--classes-source /path/onnx_inference.yaml`; used when `--classes` is omitted |
| missing labels | `--missing-label-policy create_empty`, `skip`, `error`, or `ignore` |
| clean old image folders | default `--cleanup-source-dirs`; use `--keep-source-dirs` to disable |
| date batch folder | default `--date-subdir auto`; use `--date-subdir 20260520` to set it |
| disable date folder | `--no-date-subdir` |
| allow replacing targets | `--overwrite` |
| preview only | `--dry-run` |

## Behavior

- Scans images recursively under `--input`.
- Expects labels beside images as `<image_stem>.txt`.
- Moves images to `images/train/<date>` or `images/val/<date>` and labels to matching `labels/train/<date>` or `labels/val/<date>`.
- The default date directory uses the current date in `YYYYMMDD` format. `data.yaml` still points YOLO at `images/train` and `images/val`.
- Preserves relative subdirectories by default, which avoids filename conflicts and keeps the source structure readable.
- After a successful `move`, deletes original source image subdirectories that no longer contain images, including leftover same-folder files such as JSON pre-labels. The input root itself is kept so new images can be placed there later.
- If a source directory still contains unprocessed images, cleanup skips that directory.
- Cleanup is ignored when using `--copy`.
- Writes or refreshes `data.yaml` with `path`, `train`, `val`, `nc`, and `names`.
- Class name priority is: explicit `--classes`, then `--classes-source`, then fallback labels inferred as `class_0`, `class_1`, etc. from YOLO label IDs.
- The default `--classes-source` is the project ONNX inference config, so `data.yaml` follows the same class order used by pre-labeling.
- Refuses to use an output directory that is the same as, or inside, the input directory.
