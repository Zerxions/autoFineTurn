---
name: x-anylabeling-auto-yolo
description: Open the copied X-AnyLabeling UI on a pre-labeled image folder, automatically load same-folder images and JSON labels, let the user review/edit annotations, and after the UI closes export all labels to YOLO .txt files in the same image paths. Use when the user asks to launch X-AnyLabeling for manual correction, review pre-annotations, auto-load existing JSON labels, or export edited annotations to YOLO on close.
---

# X-AnyLabeling Auto YOLO

Use this skill when the workflow is:

1. Open `autoLabel/X-AnyLabeling/anylabeling/app_auto.py`.
2. Load every image under a configured folder, keeping recursive subdirectories intact.
3. Load existing same-name JSON pre-labels next to those images.
4. Let the user edit labels in the UI.
5. After the UI window closes, export YOLO `.txt` labels next to the images.

## Python environment

Run commands after activating the target `autoFineTurn` environment and entering the project root:

```bash
conda activate autoFineTurn
cd <autoFineTurn>
```

## Command

When called by an Agent, prefer configuration from the user's natural language and convert it to command-line flags. `default_config.yaml` is only the fallback for values not provided in conversation. Command-line flags override YAML values. Use `--config /path/to/config.yaml` to load another config.

```bash
python skills/x-anylabeling-auto-yolo/scripts/review_and_export_yolo.py \
  --images /path/to/image_folder
```

With an explicit class order:

```bash
python skills/x-anylabeling-auto-yolo/scripts/review_and_export_yolo.py \
  --images /path/to/image_folder \
  --classes car,truck,bus
```

`--classes` can also be a text, JSON, or simple YAML file. If omitted, the script infers class order from existing JSON labels before opening the UI and re-scans after the UI closes.

## Behavior

- Passes `--filename <image_folder>` to `app_auto.py`, so X-AnyLabeling imports the folder recursively and auto-loads matching `<image_stem>.json` labels beside each image.
- Does not pass `--output`; this keeps edited JSON labels beside each image, including images in subfolders, and avoids creating duplicate JSON files in the root folder.
- Cleans stale root-level JSON files such as `<image_folder>/000100.json` when the matching image actually lives in a subfolder and no same-stem root image exists.
- Passes `--autosave --nodata`, so edits are saved without embedding image bytes in JSON.
- Waits for the UI process to exit.
- Runs X-AnyLabeling conversion after close. For recursive folders, each image-containing subdirectory is converted separately because X-AnyLabeling's converter scans one directory at a time.
- Writes YOLO `.txt` files directly next to each image, including images in subfolders, and does not flatten labels into the image root.
- Uses `--skip-empty-files` by default, so empty/unlabeled images do not get empty `.txt` files. Add `--no-skip-empty-files` if the user wants empty label files too.

## Options

| Need | Flag |
|---|---|
| Image folder | `--images /path/to/images` |
| Skill config | `--config /path/default_config.yaml` |
| Class order | `--classes car,truck` or `--classes /path/classes.txt` |
| YOLO export type | `--mode detect` by default; supports `segment`, `obb`, `pose` if the labels match |
| Pose export config | `--pose-cfg /path/yolov8_pose.yaml` |
| Different Python env | `--python /path/to/python` |
| Extra app flag | repeat `--extra-app-arg ARG` |
| Preview commands | `--dry-run` |
| Clean stale root JSON only | `--cleanup-only` |

## Notes

- Normal rectangle pre-labels should use `--mode detect`.
- If users care about stable class IDs, ask for an explicit `--classes` order. Inferred order follows first label occurrence in sorted image order.
- Do not run the conversion before the UI closes; the wrapper script handles that automatically after `app_auto.py` exits.
