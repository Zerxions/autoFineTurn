---
name: video-frame-extractor
description: Extract frames from video files recursively in a directory tree. Samples 1 frame every N frames (default 100), preserves the source video folder structure under the frame output root, and saves each video's frames into its own subfolder. Use when the user asks to extract, sample, slice, or split videos into image frames — especially batch processing across subdirectories for fine-tuning / training data preparation.
---

# Video Frame Extractor

Run `scripts/extract_frames.py` to sample frames from every video found under a source directory.

## Python environment

Run commands after activating the target `autoFineTurn` environment and entering the project root:

```bash
conda activate autoFineTurn
cd <autoFineTurn>
```

## Quick start

```bash
python skills/video-frame-extractor/scripts/extract_frames.py /path/to/videos
```

This walks `/path/to/videos` recursively, finds all video files, extracts 1 frame every 100 frames, and writes each video's frames to a dedicated subfolder under `images/` while preserving the video's relative source directory.
If no source argument is provided, the script reads `source` from `default_config.yaml`, currently `videos`.

## Options

When called by an Agent, prefer configuration from the user's natural language and convert it to command-line flags. `default_config.yaml` is only the fallback for values not provided in conversation. Command-line flags override YAML values.

| Flag | Default | Description |
|------|---------|-------------|
| `--config FILE` | `default_config.yaml` | Skill defaults |
| `source` | `videos` | Source video directory from YAML or positional argument |
| `--step N` | 100 | Sample 1 frame every N frames |
| `--output DIR` | `images` | Output root directory |
| `--ext .xyz …` | mp4 avi mov mkv webm flv wmv m4v ts 3gp | Additional extensions to scan |
| `--workers N` | 1 | Parallel workers for batch extraction |
| `--preserve-structure` | `true` | Preserve source video subdirectories under the output root |
| `--flat-output` | off | Disable structure preservation and use the old flat output layout |

## Extraction engine

The script prefers **ffmpeg** (fast, no Python decode). If ffmpeg is unavailable it falls back to **OpenCV** (`pip install opencv-python`).  At least one of the two must be installed on the target machine.

## Output layout

If the source tree is:

```text
videos/
├── day01/
│   └── video_01.mp4
└── day02/camera_a/
    └── video_02.mp4
```

the default output tree is:

```text
images/
├── day01/
│   └── video_01/
│       ├── 000000.jpg
│       ├── 000100.jpg
│       └── ...
└── day02/camera_a/
    └── video_02/
        ├── 000000.jpg
        └── ...
```

Use `--flat-output` only when the old layout is required.
