#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import threading
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "default_config.yaml"
MAP_METRIC_CANDIDATES = [
    "metrics/mAP50-95(B)",
    "metrics/mAP50-95(M)",
    "metrics/mAP50-95(OBB)",
    "metrics/mAP50-95(P)",
    "metrics/mAP50(B)",
    "metrics/mAP50(M)",
    "metrics/mAP50(OBB)",
    "metrics/mAP50(P)",
]
MODEL_MEMORY_PROFILES = {
    "n": {"per_image_gb": 0.55, "overhead_gb": 1.5},
    "s": {"per_image_gb": 0.85, "overhead_gb": 2.2},
    "m": {"per_image_gb": 1.25, "overhead_gb": 3.2},
    "l": {"per_image_gb": 1.75, "overhead_gb": 4.5},
    "x": {"per_image_gb": 2.35, "overhead_gb": 6.0},
    "unknown": {"per_image_gb": 1.25, "overhead_gb": 3.2},
}
TASK_MEMORY_FACTORS = {
    "detect": 1.0,
    "segment": 1.4,
    "obb": 1.15,
    "pose": 1.25,
    "classify": 0.7,
}


def _parse_scalar(value: str):
    value = value.strip()
    if value in {"[]", "{}"}:
        return [] if value == "[]" else {}
    if value.lower() in {"null", "none", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith("[") or value.startswith("{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("'\"")


def load_yaml_config(path: str | Path) -> dict:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        return {}

    result = {}
    current_key = None
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and ":" in stripped:
            key, value = stripped.split(":", 1)
            current_key = key.strip()
            value = value.strip()
            result[current_key] = _parse_scalar(value) if value else []
            continue
        if current_key and stripped.startswith("- "):
            if not isinstance(result.get(current_key), list):
                result[current_key] = []
            result[current_key].append(_parse_scalar(stripped[2:]))
    return result


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_model_value(value: object) -> object:
    text = str(value).strip()
    path = Path(text).expanduser()
    if path.is_absolute():
        return str(path)
    project_candidate = PROJECT_ROOT / path
    if project_candidate.exists() or len(path.parts) > 1:
        return str(project_candidate)
    return value


def clean_key(value: str | None) -> str:
    return (value or "").strip()


def parse_float(value: object) -> float | None:
    try:
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_epoch(row: dict[str, str], fallback: int) -> str:
    for key in row:
        if clean_key(key).lower() == "epoch":
            value = clean_key(row.get(key))
            return value or str(fallback)
    return str(fallback)


def resolve_metric_key(row: dict[str, str], monitor_metric: str) -> str | None:
    keys = {clean_key(key): key for key in row.keys()}
    requested = clean_key(monitor_metric)
    if requested and requested.lower() != "auto":
        if requested in keys:
            return keys[requested]
        for normalized, original in keys.items():
            if normalized.lower() == requested.lower():
                return original
        return None

    for candidate in MAP_METRIC_CANDIDATES:
        if candidate in keys:
            return keys[candidate]

    normalized_keys = [(clean_key(key), key) for key in row.keys()]
    for normalized, original in normalized_keys:
        if "map50-95" in normalized.lower():
            return original
    for normalized, original in normalized_keys:
        if "map50" in normalized.lower() or "map" in normalized.lower():
            return original
    return None


class MapMonitor:
    def __init__(
        self,
        project: Path,
        run_name: str | None,
        monitor_metric: str,
        min_delta: float,
    ) -> None:
        self.project = project
        self.run_name = run_name
        self.monitor_metric = monitor_metric
        self.min_delta = min_delta
        self.seen_rows: dict[Path, int] = {}
        self.best_value: float | None = None
        self.best_metric: str | None = None
        self.lock = threading.Lock()

    def find_results_files(self) -> list[Path]:
        if not self.project.exists():
            return []
        files = sorted(self.project.rglob("results.csv"), key=lambda path: path.stat().st_mtime)
        if not self.run_name:
            return files
        filtered = []
        for path in files:
            run_dir = path.parent.name
            if run_dir == self.run_name or run_dir.startswith(self.run_name):
                filtered.append(path)
        return filtered or files

    def read_rows(self, csv_path: Path) -> list[dict[str, str]]:
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = []
                for row in reader:
                    rows.append({clean_key(key): clean_key(value) for key, value in row.items() if key is not None})
                return rows
        except (OSError, csv.Error):
            return []

    def prime(self) -> None:
        with self.lock:
            for csv_path in self.find_results_files():
                rows = self.read_rows(csv_path)
                self.seen_rows[csv_path] = len(rows)

    def check(self) -> None:
        with self.lock:
            for csv_path in self.find_results_files():
                rows = self.read_rows(csv_path)
                already_seen = self.seen_rows.get(csv_path, 0)
                if len(rows) <= already_seen:
                    continue

                for index, row in enumerate(rows[already_seen:], start=already_seen + 1):
                    metric_key = resolve_metric_key(row, self.monitor_metric)
                    if metric_key is None:
                        continue
                    value = parse_float(row.get(metric_key))
                    if value is None:
                        continue

                    previous = self.best_value
                    improved = previous is None or value > previous + self.min_delta
                    if improved:
                        self.best_value = value
                        self.best_metric = clean_key(metric_key)
                        self.print_improvement(csv_path, row, index, clean_key(metric_key), value, previous)

                self.seen_rows[csv_path] = len(rows)

    def print_improvement(
        self,
        csv_path: Path,
        row: dict[str, str],
        row_index: int,
        metric_key: str,
        value: float,
        previous: float | None,
    ) -> None:
        run_dir = csv_path.parent
        best_model = run_dir / "weights" / "best.pt"
        previous_text = "none" if previous is None else f"{previous:.6f}"
        epoch = parse_epoch(row, row_index)
        print(
            "[MAP_IMPROVED] "
            f"epoch={epoch} metric={metric_key} value={value:.6f} "
            f"previous={previous_text} run={run_dir} best={best_model}",
            flush=True,
        )


class MonitorThread(threading.Thread):
    def __init__(self, monitor: MapMonitor, poll_interval: float) -> None:
        super().__init__(daemon=True)
        self.monitor = monitor
        self.poll_interval = max(float(poll_interval), 0.5)
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.wait(self.poll_interval):
            self.monitor.check()

    def stop(self) -> None:
        self.stop_event.set()


def is_auto_batch(value: object) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in {"", "auto", "adaptive", "none", "null", "~"}


def parse_first_device_index(device: object | None) -> int | None:
    if device is None:
        return 0
    text = str(device).strip().lower()
    if text in {"", "none", "null", "~"}:
        return 0
    if text == "cpu" or text.startswith("mps"):
        return None
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else 0


def query_gpu_memory_gb(device: object | None) -> tuple[float | None, str]:
    device_index = parse_first_device_index(device)
    if device_index is None:
        return None, "cpu"

    command = [
        "nvidia-smi",
        f"--id={device_index}",
        "--query-gpu=memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None, "unavailable"

    first_line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    numbers = [parse_float(item) for item in first_line.split(",")]
    numbers = [number for number in numbers if number is not None]
    if not numbers:
        return None, "unavailable"
    free_mb = numbers[0]
    return free_mb / 1024.0, f"nvidia-smi:gpu{device_index}"


def infer_model_size_profile(model: object, configured_profile: object | None) -> str:
    configured = str(configured_profile or "auto").strip().lower()
    if configured in MODEL_MEMORY_PROFILES and configured != "auto":
        return configured

    stem = Path(str(model)).stem.lower()
    patterns = [
        r"yolo[a-z]*\d*([nslmx])(?:[-_.]|$)",
        r"(?:^|[-_])([nslmx])(?:[-_]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, stem)
        if match:
            return match.group(1)
    return "unknown"


def image_area_scale(imgsz: object) -> float:
    text = str(imgsz).strip().lower()
    numbers = [float(item) for item in re.findall(r"\d+(?:\.\d+)?", text)]
    if not numbers:
        return 1.0
    if len(numbers) == 1:
        width = height = numbers[0]
    else:
        width, height = numbers[0], numbers[1]
    return max((width * height) / (640.0 * 640.0), 0.05)


def clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(value, maximum))


def resolve_auto_batch(args: argparse.Namespace) -> int | object:
    if not args.adaptive_batch or not is_auto_batch(args.batch):
        return args.batch

    fallback = int(args.adaptive_batch_fallback)
    minimum = int(args.adaptive_batch_min)
    maximum = max(int(args.adaptive_batch_max), minimum)
    memory_fraction = float(args.adaptive_batch_memory_fraction)

    manual_memory = parse_float(args.gpu_memory_gb)
    if manual_memory is not None:
        available_gb = manual_memory
        memory_source = "manual"
    else:
        available_gb, memory_source = query_gpu_memory_gb(args.device)

    profile_name = infer_model_size_profile(args.model, args.model_size_profile)
    profile = MODEL_MEMORY_PROFILES.get(profile_name, MODEL_MEMORY_PROFILES["unknown"])
    scale = image_area_scale(args.imgsz)
    task_factor = TASK_MEMORY_FACTORS.get(str(args.task), 1.0)
    amp_factor = 0.75 if bool(args.amp) else 1.0

    if available_gb is None:
        batch = clamp(fallback, minimum, maximum)
        print(
            "[AUTO_BATCH] "
            f"batch={batch} reason=no_gpu_memory_info fallback={fallback} "
            f"model_profile={profile_name} imgsz={args.imgsz} device={args.device}",
            flush=True,
        )
        return batch

    budget_gb = max(available_gb * memory_fraction - float(profile["overhead_gb"]), 0.0)
    per_image_gb = float(profile["per_image_gb"]) * scale * task_factor * amp_factor
    estimated = int(budget_gb // max(per_image_gb, 0.05))
    batch = clamp(max(estimated, minimum), minimum, maximum)
    print(
        "[AUTO_BATCH] "
        f"batch={batch} available_gb={available_gb:.2f} memory_source={memory_source} "
        f"budget_gb={budget_gb:.2f} model_profile={profile_name} imgsz={args.imgsz} "
        f"area_scale={scale:.2f} task={args.task} amp={args.amp} "
        f"per_image_gb={per_image_gb:.2f} limits={minimum}-{maximum}",
        flush=True,
    )
    return batch


def normalize_train_value(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, list, tuple)):
        return value
    text = str(value).strip()
    parsed = _parse_scalar(text)
    if parsed != text:
        return parsed

    if "," in text or "x" in text.lower():
        numbers = [int(float(item)) for item in re.findall(r"\d+(?:\.\d+)?", text)]
        if len(numbers) > 1:
            return numbers
    return parsed


def add_train_kwarg(kwargs: dict[str, object], key: str, value: object | None) -> None:
    if value is not None:
        kwargs[key] = normalize_train_value(value)


def parse_extra_train_args(extra_args: list[str]) -> dict[str, object]:
    parsed = {}
    for item in extra_args:
        if not item:
            continue
        if "=" not in item:
            parsed[item] = True
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        if key:
            parsed[key] = normalize_train_value(value)
    return parsed


def build_train_kwargs(args: argparse.Namespace) -> dict[str, object]:
    kwargs: dict[str, object] = {}
    add_train_kwarg(kwargs, "data", str(resolve_project_path(str(args.data)).resolve()))
    add_train_kwarg(kwargs, "epochs", args.epochs)
    add_train_kwarg(kwargs, "imgsz", args.imgsz)
    add_train_kwarg(kwargs, "batch", args.batch)
    add_train_kwarg(kwargs, "device", args.device)
    add_train_kwarg(kwargs, "workers", args.workers)
    add_train_kwarg(kwargs, "project", str(resolve_project_path(str(args.project)).resolve()))
    add_train_kwarg(kwargs, "name", args.name)
    add_train_kwarg(kwargs, "exist_ok", args.exist_ok)
    add_train_kwarg(kwargs, "resume", args.resume)
    add_train_kwarg(kwargs, "patience", args.patience)
    add_train_kwarg(kwargs, "optimizer", args.optimizer)
    add_train_kwarg(kwargs, "lr0", args.lr0)
    add_train_kwarg(kwargs, "weight_decay", args.weight_decay)
    add_train_kwarg(kwargs, "seed", args.seed)
    add_train_kwarg(kwargs, "cache", args.cache)
    add_train_kwarg(kwargs, "amp", args.amp)
    add_train_kwarg(kwargs, "plots", args.plots)
    add_train_kwarg(kwargs, "save_period", args.save_period)
    kwargs.update(parse_extra_train_args(args.extra_arg))
    return kwargs


def format_train_kwargs(kwargs: dict[str, object]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in kwargs.items())


def print_api_preview(model_path: object, train_kwargs: dict[str, object]) -> None:
    print("Ultralytics Python API:")
    print("from ultralytics import YOLO")
    print(f"model = YOLO({str(model_path)!r})")
    print(f"model.train({format_train_kwargs(train_kwargs)})", flush=True)


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Skill default YAML config.")
    bootstrap_args, _ = bootstrap.parse_known_args()
    config = load_yaml_config(bootstrap_args.config)

    parser = argparse.ArgumentParser(
        description="Run Ultralytics YOLO Python-API training and report validation mAP improvements.",
        parents=[bootstrap],
    )
    parser.add_argument("--data", default=config.get("data"), help="YOLO data.yaml path.")
    parser.add_argument("--model", default=config.get("model"), help="Model weights or YAML, for example yolo26n.pt.")
    parser.add_argument("--task", default=config.get("task") or "detect", choices=["detect", "segment", "obb", "pose", "classify"])
    parser.add_argument("--epochs", type=int, default=int(config.get("epochs") or 100))
    parser.add_argument("--imgsz", default=config.get("imgsz") or 640)
    parser.add_argument("--batch", default=config.get("batch") if config.get("batch") is not None else "auto")
    parser.add_argument("--device", default=config.get("device"))
    parser.add_argument("--workers", type=int, default=int(config.get("workers") or 8))
    parser.add_argument("--project", default=config.get("project") or str(PROJECT_ROOT / "runs" / "ultralytics"))
    parser.add_argument("--name", default=config.get("name") or "autoFineTurn")
    parser.add_argument("--exist-ok", dest="exist_ok", action="store_true", default=bool(config.get("exist_ok", False)))
    parser.add_argument("--no-exist-ok", dest="exist_ok", action="store_false")
    parser.add_argument("--resume", dest="resume", action="store_true", default=bool(config.get("resume", False)))
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--patience", default=config.get("patience"))
    parser.add_argument("--optimizer", default=config.get("optimizer"))
    parser.add_argument("--lr0", default=config.get("lr0"))
    parser.add_argument("--weight-decay", dest="weight_decay", default=config.get("weight_decay"))
    parser.add_argument("--seed", default=config.get("seed"))
    parser.add_argument("--cache", default=config.get("cache"))
    parser.add_argument("--amp", dest="amp", action="store_true", default=bool(config.get("amp", True)))
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--plots", dest="plots", action="store_true", default=bool(config.get("plots", True)))
    parser.add_argument("--no-plots", dest="plots", action="store_false")
    parser.add_argument("--save-period", dest="save_period", default=config.get("save_period"))
    parser.add_argument("--adaptive-batch", dest="adaptive_batch", action="store_true", default=bool(config.get("adaptive_batch", True)))
    parser.add_argument("--no-adaptive-batch", dest="adaptive_batch", action="store_false")
    parser.add_argument("--adaptive-batch-min", type=int, default=int(config.get("adaptive_batch_min") or 1))
    parser.add_argument("--adaptive-batch-max", type=int, default=int(config.get("adaptive_batch_max") or 64))
    parser.add_argument("--adaptive-batch-memory-fraction", type=float, default=float(config.get("adaptive_batch_memory_fraction") or 0.8))
    parser.add_argument("--adaptive-batch-fallback", type=int, default=int(config.get("adaptive_batch_fallback") or 8))
    parser.add_argument("--model-size-profile", default=config.get("model_size_profile") or "auto", choices=["auto", "n", "s", "m", "l", "x", "unknown"])
    parser.add_argument("--gpu-memory-gb", default=config.get("gpu_memory_gb"), help="Override available GPU memory for adaptive batch estimation.")
    parser.add_argument("--monitor-metric", default=config.get("monitor_metric") or "auto")
    parser.add_argument("--min-delta", type=float, default=float(config.get("min_delta") or 0.0))
    parser.add_argument("--poll-interval", type=float, default=float(config.get("poll_interval") or 2.0))
    parser.add_argument("--extra-arg", action="append", default=list(config.get("extra_args") or []))
    parser.add_argument("--dry-run", action="store_true", help="Print the Python API call and exit without training.")
    args = parser.parse_args()

    if not args.data:
        parser.error("--data is required, either as an argument or in default_config.yaml")
    if not args.model:
        parser.error("--model is required, either as an argument or in default_config.yaml")
    return args


def validate_args(args: argparse.Namespace) -> tuple[Path, Path]:
    data_path = resolve_project_path(str(args.data)).resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"data.yaml does not exist: {data_path}")
    project_path = resolve_project_path(str(args.project)).resolve()
    return data_path, project_path


def run_training(args: argparse.Namespace, train_kwargs: dict[str, object], project_path: Path) -> int:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed in this Python environment. "
            "Run this script with a Python environment that can import `ultralytics`."
        ) from exc

    monitor = MapMonitor(
        project=project_path,
        run_name=str(args.name) if args.name else None,
        monitor_metric=str(args.monitor_metric),
        min_delta=float(args.min_delta),
    )
    monitor.prime()
    monitor_thread = MonitorThread(monitor, args.poll_interval)

    print_api_preview(args.model, train_kwargs)
    print(f"Monitoring mAP from: {project_path}", flush=True)
    model = YOLO(str(args.model))

    monitor_thread.start()
    try:
        model.train(**train_kwargs)
    finally:
        monitor_thread.stop()
        monitor_thread.join(timeout=5)
        monitor.check()

    print("Training finished successfully.", flush=True)
    return 0


def main() -> None:
    args = parse_args()
    args.model = resolve_model_value(args.model)
    _, project_path = validate_args(args)
    args.batch = resolve_auto_batch(args)
    train_kwargs = build_train_kwargs(args)

    if args.dry_run:
        print_api_preview(args.model, train_kwargs)
        print(f"Monitoring mAP from: {project_path}")
        print("Dry run only. Training was not started.")
        return

    sys.exit(run_training(args, train_kwargs, project_path))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
