# autoFineTurn

`autoFineTurn` 是一套本地目标检测数据闭环流程，用来把视频或图片快速变成 YOLO 训练数据，并启动 Ultralytics 训练。

当前流程由 6 个本地 skill 组成：

| Skill | 作用 |
|---|---|
| `video-frame-extractor` | 递归抽取视频帧，默认保留视频目录结构 |
| `auto-prelabel-openclaw` | ONNX 检测、SAM3 框分割、能量边界修正、模板召回，输出预标注 JSON |
| `x-anylabeling-auto-yolo` | 打开 X-AnyLabeling 校正预标注，关闭 UI 后导出 YOLO `.txt` |
| `video-to-prelabel-fullflow` | 串联抽帧、预标注、人工校正和 YOLO 导出 |
| `yolo-random-splitter` | 将图片和 YOLO 标签随机划分为训练集/验证集 |
| `ultralytics-trainer` | 用 `YOLO(...).train(...)` 启动训练，并在 mAP 改进时打印通知 |

## 项目结构

```text
<autoFineTurn>/
├── autoLabel/
│   ├── onnx/
│   │   ├── inference.py
│   │   └── models/
│   ├── sam3/
│   ├── X-AnyLabeling/
│   └── configs/
│       └── onnx_inference.yaml
├── skills/
├── videos/                 # 默认视频输入
├── images/                 # 默认抽帧和预标注工作目录
├── datasets/               # 默认 YOLO 数据集输出
├── runs/                   # 默认训练输出
├── requirements.txt
└── yolo26n.pt
```

## 部署到新设备

把整个项目目录复制到新设备后，先创建项目专用 conda 环境，Python 版本使用 3.12：

```bash
conda create -n autoFineTurn python=3.12
conda activate autoFineTurn
cd <autoFineTurn>
python -m pip install -r requirements.txt
```

默认配置已经改成项目相对路径，脚本会根据自身位置自动找到 `<autoFineTurn>`。因此换机器时不需要修改旧的 `/home/...` 路径。

系统依赖：

- NVIDIA 驱动、CUDA 运行环境和可用 GPU。
- `ffmpeg`，用于视频抽帧；没有时会尝试 OpenCV 兜底。
- `nvidia-smi`，训练 skill 用它估算可用显存并自动选择 batch。

注意：不要同时安装 `onnxruntime` 和 `onnxruntime-gpu`。本项目默认使用 `onnxruntime-gpu`。

## 默认路径

默认值写在各 skill 的 `default_config.yaml` 中。Agent 调度时优先使用用户自然语言中的配置，并把这些配置转换为命令行参数；没有说明的参数再读取 YAML 默认值。

| 配置 | 默认值 |
|---|---|
| 视频输入 | `videos` |
| 抽帧和预标注目录 | `images` |
| YOLO 数据集 | `datasets/yolo_dataset` |
| 训练输出 | `runs/ultralytics` |
| ONNX 配置 | `autoLabel/configs/onnx_inference.yaml` |
| ONNX 模型 | `autoLabel/onnx/models/best.onnx` |
| SAM3 权重 | `autoLabel/sam3/models/sam3.pt` |
| 训练初始权重 | `yolo26n.pt` |

类别信息统一从 `autoLabel/configs/onnx_inference.yaml` 读取。`yolo-random-splitter` 生成 `data.yaml` 时也会默认使用这里的 `classes` 顺序。

## Agent 接入

这些 skill 的最终使用方式不是手动记命令，而是在 Agent 对话中先用自然语言让 Agent 加载 `skills/` 目录，再通过自然语言触发对应流程。Agent 读取每个 skill 目录中的 `SKILL.md` 后，就可以根据用户一句话选择并执行对应脚本。

Agent 接入时需要配置 4 件事：

| 配置项 | 推荐值 |
|---|---|
| 项目根目录 | `<autoFineTurn>` |
| Skill 目录 | `<autoFineTurn>/skills` |
| Python 环境 | conda 环境 `autoFineTurn` |
| 默认工作目录 | `<autoFineTurn>` |

Agent 的具体产品不同，但使用方式相同：通过对话让 Agent 加载这些技能，让 Agent 能看到 `SKILL.md`，能在项目根目录执行脚本，并默认使用 `autoFineTurn` conda 环境。

技能加载和技能执行都优先通过自然语言完成。用户在对话里说明的输入路径、类别、模型路径、图像分辨率、抽帧间隔、训练 epoch、batch、GPU 等参数，应由 Agent 解析后转换成脚本命令行参数；如果用户执行技能时没有提供某些配置参数，就使用对应 skill 的 `default_config.yaml` 默认值。

推荐配置优先级：

```text
用户本轮自然语言配置 > Agent 生成的命令行参数 > 自定义 config 文件 > skill/default_config.yaml > 脚本内置默认值
```

### 接入方式

推荐先在 Agent 对话中加载技能，例如：

```text
请加载 <autoFineTurn>/skills 目录下的 autoFineTurn 技能，读取每个 SKILL.md，并把这些技能作为当前项目可用能力。
```

或者：

```text
当前项目根目录是 <autoFineTurn>，请把 skills 目录作为技能库加载。后续我会用自然语言调度这些技能。
```

加载后再通过自然语言执行技能。执行时可以在对话中补充配置参数；没有补充的参数就使用 `default_config.yaml`。

如果 Agent 支持配置技能目录，直接把 skill root 指向：

```text
<autoFineTurn>/skills
```

如果 Agent 只支持全局技能目录，可以把这 6 个 skill 软链接或复制到它自己的 skills 目录。推荐软链接，方便本项目更新后自动生效：

```bash
ln -s <autoFineTurn>/skills/video-frame-extractor <agent_skills_dir>/video-frame-extractor
ln -s <autoFineTurn>/skills/auto-prelabel-openclaw <agent_skills_dir>/auto-prelabel-openclaw
ln -s <autoFineTurn>/skills/x-anylabeling-auto-yolo <agent_skills_dir>/x-anylabeling-auto-yolo
ln -s <autoFineTurn>/skills/video-to-prelabel-fullflow <agent_skills_dir>/video-to-prelabel-fullflow
ln -s <autoFineTurn>/skills/yolo-random-splitter <agent_skills_dir>/yolo-random-splitter
ln -s <autoFineTurn>/skills/ultralytics-trainer <agent_skills_dir>/ultralytics-trainer
```

如果 Agent 不支持技能目录，但支持项目说明或系统提示，可以把下面这段作为项目级说明：

```text
当前项目根目录是 <autoFineTurn>。
请先加载 <autoFineTurn>/skills 下的技能，读取每个 SKILL.md 作为可用能力。
执行 Python 脚本前先使用 conda 环境 autoFineTurn。
所有相对路径都以 <autoFineTurn> 为项目根目录解析。
执行技能时，优先从用户自然语言中提取配置，并转换为命令行参数。
如果用户没有在对话中说明某些参数，就使用各 skill 的 default_config.yaml 默认值。
只有需要长期改变默认行为时，才修改 default_config.yaml。
长流程先运行 --dry-run 预览，再执行正式命令。
```

### 自然语言调度示例

```text
从 videos 目录开始执行视频到预标注流程，先 dry-run 检查，确认无误后正式运行。
```

```text
把当前 images 目录整理成 YOLO 数据集，类别顺序使用 onnx_inference.yaml 中的 classes。
```

```text
启动 Ultralytics 训练，自动根据显存选择 batch，并在 mAP 提升时通知我。
```

```text
按照 README 的 autoFineTurn 流程，完成预标注、数据集划分和训练。
```

带配置的自然语言示例：

```text
用 videos/new_batch 作为视频输入，抽帧间隔 50，类别使用 Pedestrian,Vehicle,Drone，ONNX 输入分辨率 960x544。
```

```text
把训练集比例改成 0.85，移动到 datasets/yolo_dataset，日期目录使用今天，整理完成后删除原始 images 子目录。
```

```text
训练使用 yolo26n.pt，epochs 150，imgsz 960，batch 根据 24GB 显存自动估算，device 0。
```

Agent 调度完整流程时，推荐按以下顺序调用 skill：

1. `video-to-prelabel-fullflow`
2. `yolo-random-splitter`
3. `ultralytics-trainer`

### Agent 权限要求

Agent 需要具备以下能力：

- 能在 `<autoFineTurn>` 下读写文件。
- 能执行 shell 命令和 Python 脚本。
- 能使用 `conda activate autoFineTurn` 后的 Python 环境。
- 能访问 GPU、`nvidia-smi` 和 `ffmpeg`。
- 若运行 X-AnyLabeling，需要允许打开本机 GUI 程序。

## 快速流程

先预览视频到预标注阶段：

```bash
conda activate autoFineTurn
cd <autoFineTurn>
python skills/video-to-prelabel-fullflow/scripts/video_to_prelabel.py --dry-run
```

正式执行视频抽帧、ONNX+SAM3 预标注、X-AnyLabeling 校正和 YOLO 导出：

```bash
python skills/video-to-prelabel-fullflow/scripts/video_to_prelabel.py
```

UI 校正完成并关闭后，划分 YOLO 数据集：

```bash
python skills/yolo-random-splitter/scripts/split_yolo_dataset.py --dry-run
python skills/yolo-random-splitter/scripts/split_yolo_dataset.py
```

启动训练：

```bash
python skills/ultralytics-trainer/scripts/train_ultralytics.py --dry-run
python skills/ultralytics-trainer/scripts/train_ultralytics.py
```

训练过程中，mAP 有提升时会打印类似：

```text
[MAP_IMPROVED] epoch=12 metric=metrics/mAP50-95(B) value=0.428310 previous=0.401220 run=... best=...
```

## 常用命令

只抽帧：

```bash
python skills/video-frame-extractor/scripts/extract_frames.py
```

只对图片目录做预标注：

```bash
python skills/auto-prelabel-openclaw/scripts/prelabel_pipeline.py \
  --input images \
  --device cuda
```

只打开 X-AnyLabeling 校正并导出 YOLO：

```bash
python skills/x-anylabeling-auto-yolo/scripts/review_and_export_yolo.py \
  --images images
```

手动指定类别顺序导出或整理数据集：

```bash
python skills/yolo-random-splitter/scripts/split_yolo_dataset.py \
  --input images \
  --output datasets/yolo_dataset \
  --classes Pedestrian,Vehicle,Airliner,Bird,Drone,Fighter,Helicopter,Balloon,Transport,LandingGear
```

训练时指定模型和分辨率：

```bash
python skills/ultralytics-trainer/scripts/train_ultralytics.py \
  --data datasets/yolo_dataset/data.yaml \
  --model yolo26n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch auto \
  --device 0
```

## 输出结果

抽帧、预标注和人工校正阶段会在 `images/` 中保留源视频目录结构：

```text
images/
└── <video_parent>/
    └── <video_name>/
        ├── 000000.jpg
        ├── 000000.json
        ├── 000000.txt
        └── ...
```

数据集整理后输出 YOLO 标准结构：

```text
datasets/yolo_dataset/
├── images/
│   ├── train/<YYYYMMDD>/
│   └── val/<YYYYMMDD>/
├── labels/
│   ├── train/<YYYYMMDD>/
│   └── val/<YYYYMMDD>/
└── data.yaml
```

`yolo-random-splitter` 默认使用 `move` 模式，成功整理后会清理已经搬空的原始图片子目录，方便后续接收新视频或新图片。

## 调整配置

推荐优先在对话里配置参数，让 Agent 转成命令行参数执行。只有某些设置需要长期固定为默认值时，再修改这些文件：

- `autoLabel/configs/onnx_inference.yaml`：ONNX 模型、推理分辨率、类别和阈值。
- `skills/video-frame-extractor/default_config.yaml`：视频输入、抽帧间隔和输出目录。
- `skills/video-to-prelabel-fullflow/default_config.yaml`：视频到预标注的完整流程默认值。
- `skills/yolo-random-splitter/default_config.yaml`：训练/验证比例、日期目录、是否移动文件。
- `skills/ultralytics-trainer/default_config.yaml`：训练模型、epoch、imgsz、batch、输出目录。

所有相对路径都按项目根目录解析；绝对路径仍然可以在命令行或 YAML 中使用。

## 常见问题

`ModuleNotFoundError: ultralytics`

当前 Python 环境缺训练依赖，执行：

```bash
python -m pip install -r requirements.txt
```

`CUDAExecutionProvider is unavailable`

通常是 `onnxruntime-gpu`、CUDA 或驱动没有配置好。确认当前环境没有混装 CPU 版 `onnxruntime`。

`data.yaml does not exist`

先执行 `yolo-random-splitter`，或者检查 `skills/ultralytics-trainer/default_config.yaml` 中的 `data` 路径。

X-AnyLabeling 没有加载到标签

确认图片同目录存在同名 `.json`，例如 `000000.jpg` 对应 `000000.json`。关闭 UI 后才会导出同名 `.txt`。
