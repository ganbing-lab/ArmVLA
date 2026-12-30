"""Read-only RAW v2 preflight shared by export and independent reload checks."""

import json
import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import av
from av.codec.hwaccel import HWAccel

from collect.services.validation import inspect_streams
from collect.timestamps import joint_names
from .align import load_training_data


def image_key(camera):
    return f"observation.images.{camera}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decode(path, shape, device=None):
    """Decode to EOF, including unselected frames. Never use the container frame count."""
    accel = HWAccel(device, allow_software_fallback=False) if device else None
    with av.open(str(path), hwaccel=accel) as video:
        stream = video.streams.video[0]
        if device and not stream.codec_context.is_hwaccel:
            raise RuntimeError(f"{path}: {device} decoder unavailable")
        stream.codec_context.options = {"err_detect": "explode"}
        for index, frame in enumerate(video.decode(stream)):
            if frame.is_corrupt or (frame.height, frame.width, 3) != shape:
                raise ValueError(f"{path} frame {index}: corrupt or unexpected resolution")
            yield frame


def selected_frames(source, camera, rows, device=None, *, native=False):
    """Monotone sidecar indices allow a bounded-memory sequential decode."""
    path = source.path / f"{camera}.mp4"
    frames = decode(path, source.shapes[camera], device)
    index = -1
    try:
        for row in rows:
            target = row["frames"][camera]
            while index < target:
                frame = next(frames, None)
                if frame is None:
                    raise ValueError(f"{source.path}: missing {camera} frame {target}")
                index += 1
            yield frame if native else frame.to_ndarray(format="rgb24")
        # Unselected tail frames also have to decode, even past the last training sample.
        count = index + 1 + sum(1 for _ in frames)
        expected = source.streams[camera]["count"]
        if count != expected:
            raise ValueError(f"{path}: decoded {count} frames for {expected} timestamps")
    finally:
        frames.close()


def finish_frames(images):
    for frames in images.values():
        if next(frames, None) is not None:
            raise ValueError("Unconsumed training samples")


@dataclass
class Source:
    path: Path
    names: list[str]
    shapes: dict[str, tuple[int, int, int]]
    task: str
    outcome: str
    config_hash: str
    streams: dict
    segments: list[list[dict]]
    display_name: str
    test_only: bool
    recording_id: str | None = None


def inspect_episode(path, fps, *, check_video=True):
    data = load_training_data(path)
    meta, quality, config = data.meta, data.quality, data.config
    if meta["episode_id"] != path.name or meta["motion_file"] != "motion.csv":
        raise ValueError("unexpected episode_id or motion_file")
    if quality["errors"] or type(quality["training_rows"]) is not int or quality["training_rows"] <= 0:
        raise ValueError("invalid quality report")
    recording_id = meta.get("recording_id")
    if recording_id is not None and (not isinstance(recording_id, str) or not recording_id.strip()):
        raise ValueError("invalid recording_id")
    task = meta["language"]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("empty language")
    success = meta.get("success")
    if success is not None and not isinstance(success, bool):
        raise ValueError("success must be boolean or null")
    outcome = {None: "unknown", True: "success", False: "failure"}[success]

    policy = config["recording"]
    if policy.get("read_executor_feedback", True) is not True:
        raise ValueError("encoder feedback disabled")
    for key in ("max_step_rad", "max_gap_sec", "min_fps_ratio", "min_overlap_ratio"):
        value = policy.get(key, 1)
        if not math.isfinite(value) or value <= 0 or (key.endswith("ratio") and value > 1):
            raise ValueError(f"invalid {key}")
    cameras = config["cameras"]
    views = data.cameras
    duration = quality["duration_sec"]
    for value in (duration, meta["fps"], *(cameras[c]["fps"] for c in views)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("invalid duration or fps")

    joints, commands, times = data.joint_ts, data.commands, data.cameras
    if any(b <= a or b - a > policy.get("max_gap_sec", 0.25) for a, b in pairwise(commands)):
        raise ValueError("command timestamp discontinuity")
    if round(joints[-1], 3) != meta["duration_sec"]:
        raise ValueError("duration_sec inconsistent with joints")
    report = inspect_streams(joints, times, duration, meta["fps"], policy, cameras)
    if report["errors"]:
        raise ValueError(", ".join(report["errors"]))
    rows = list(data.rows(fps))
    accepted = len(rows) if fps == meta["fps"] else sum(1 for _ in data.rows())
    if quality["training_rows"] != accepted:
        raise ValueError("quality.training_rows inconsistent with capture grid")
    shapes = {}
    for c in views:
        shape = (cameras[c]["height"], cameras[c]["width"], 3)
        if any(type(n) is not int or n <= 0 or n % 2 for n in shape[:2]):
            raise ValueError(f"{c}: H.264 yuv420p requires even dimensions")
        if check_video:
            count = sum(1 for _ in decode(path / f"{c}.mp4", shape))
            if count != len(times[c]):
                raise ValueError(f"{c}: decoded {count} frames for {len(times[c])} timestamps")
        else:
            # Catch missing inputs and invalid containers across the batch before writing.
            with av.open(str(path / f"{c}.mp4")) as video:
                if not video.streams.video:
                    raise ValueError(f"{c}.mp4: no video stream")
        shapes[c] = shape

    segments = [[rows[0]]]
    for prev, row in pairwise(rows):
        if not math.isclose(row["timestamp"] - prev["timestamp"], 1 / fps, abs_tol=1e-8):
            segments.append([])
        segments[-1].append(row)
    return Source(path, joint_names(config), shapes, task, outcome, meta["config_sha256"],
                  report["streams"], segments, meta.get("display_name", path.name), meta.get("test_only", False),
                  recording_id)


def inspect_batch(raw, episodes, fps, *, check_video=True):
    if type(fps) is not int or fps <= 0:
        raise ValueError("fps must be a positive integer")
    available = {p.name: p for p in raw.iterdir() if p.is_dir() and p.name.startswith("episode_")}
    names = sorted(available) if episodes is None else episodes
    if not names or len(names) != len(set(names)):
        raise ValueError("no episodes or duplicate selection")
    sources, failures = [], {}
    for name in names:
        try:
            if name not in available:
                raise ValueError("episode not found")
            source = inspect_episode(available[name], fps, check_video=check_video)
            if sources and source.names != sources[0].names:
                raise ValueError("incompatible joint names")
            if sources and source.shapes != sources[0].shapes:
                raise ValueError(f"incompatible camera names or resolutions: {source.shapes} vs "
                                 f"{sources[0].path.name} {sources[0].shapes}. "
                                 "Select matching episodes with --episode or export separately.")
            sources.append(source)
        except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError, av.FFmpegError) as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
    if failures:
        raise ValueError(json.dumps(failures, ensure_ascii=False, indent=2))
    return sources


def manifest(sources, fps, robot_type, units):
    records = []
    for source in sources:
        for segment, rows in enumerate(source.segments):
            records.append(dict(episode_index=len(records), source=source.path.name,
                                segment=segment, frames=len(rows), task=source.task,
                                display_name=source.display_name, test_only=source.test_only,
                                outcome=source.outcome, config_sha256=source.config_hash,
                                grid_start=rows[0]["timestamp"], grid_end=rows[-1]["timestamp"]))
            if source.recording_id is not None:
                records[-1]["recording_id"] = source.recording_id
    return dict(fps=fps, robot_type=robot_type, joint_names=sources[0].names,
                telemetry_units=units,
                shapes={c: list(s) for c, s in sources[0].shapes.items()},
                streams={s.path.name: s.streams for s in sources},
                total_frames=sum(r["frames"] for r in records), episodes=records)
