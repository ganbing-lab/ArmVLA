"""Independent checks on the virtual 50 Hz bus and two 30 Hz camera clocks."""
import argparse
import json
from io import BytesIO
import math
from pathlib import Path

import numpy as np
from PIL import Image

from collect.services.diagnostics import save_json
from train.convert.to_lerobot import convert
from train.convert.validate import validate
from train.observations import load_training_dataset
from train.viewer.data import load
from train.viewer.media import inspect_videos


def verify_timing(series, cycles):
    # No production alignment helper here. Controller, write and feedback finish
    # at +0.5, +1 and +2 ms. Both image streams start at +2 ms.
    # Camera CSVs store six decimal places, including exact half-frame ties.
    frame_tolerance = 1 / 60 + 0.5e-6
    expected = math.floor(((cycles - 1) / 50 + .001 - .05 - .002) * 20) + 1
    if len(series["time"]) != expected:
        raise AssertionError("incorrect number of grid rows")
    for i in range(expected):
        t = i / 20 + .002
        if (abs(series["grid"][i] - t) > 1e-8
                or abs(series["feedback"][i] - t) > .0100001
                or abs(series["command"][i] - t - .05) > .0100001
                or any(abs(times[i] - t) > frame_tolerance for times in series["camera_time"].values())):
            raise AssertionError(f"wrong time alignment at sample {i}")
    if not any(a != b for a, b in zip(series["state"], series["action"])):
        raise AssertionError("feedback and targets must differ")
    for key in ("velocity", "load", "current"):
        if not any(any(row) for row in series[key]):
            raise AssertionError(f"missing virtual signal: {key}")


def run(output):
    raw, dst = output / "raw", output / "lerobot"
    entry, = raw.glob("episode_*")
    meta = json.loads((entry / "meta.json").read_text(encoding="utf8"))
    if meta.get("telemetry_source") != "simulated" or meta.get("test_only") is not True:
        raise ValueError("expected a virtual test-only input")
    convert(raw, dst, fps=20, cpu=True)
    result = validate(raw, dst)
    clip, = load(raw, dst)
    videos = inspect_videos([clip])
    try:
        if clip.errors or not clip.test_only or result["observation_dim"] != 28:
            raise AssertionError(f"invalid paired viewer data: {clip.errors}")
        if not clip.recording_id or clip.recording_id != meta.get("recording_id"):
            raise AssertionError("missing or inconsistent recording ID")
        verify_timing(clip.series, meta["num_frames"])
        for (_, camera), (path, indices) in clip.media.items():
            for i in (0, len(indices) // 2, -1, 1):
                with Image.open(BytesIO(videos[path].preview(indices[i]))) as image:
                    r, _, b = image.getpixel((1, 1))
                    if (r - b if camera == "chest" else b - r) < 100:
                        raise AssertionError(f"wrong view: {camera}")
                    # The marker's center encodes the original camera frame number.
                    source_index = clip.series["frames"][camera][i]
                    x = 10 + source_index * 4 % (image.width - 20)
                    row = np.asarray(image, dtype=np.int16)[image.height // 2]
                    green = np.flatnonzero(row[:, 1] > row[:, (0, 2)].max(axis=1) + 50)
                    if not len(green) or abs(float(green.mean()) - x) > 2:
                        raise AssertionError(f"wrong frame: {camera} at {source_index}")
    finally:
        for video in videos.values():
            if not isinstance(video, str):
                video.close()
    try:
        load_training_dataset(dst)
    except ValueError as exc:
        if "没有可训练片段" not in str(exc):
            raise
    else:
        raise AssertionError("virtual data must not enter training")
    result.update(training_refused=True, viewer_checked=True, timing_checked=True)
    save_json(output, "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
