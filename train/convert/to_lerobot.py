"""Offline export. Run from the repository root with python -m train.convert.to_lerobot."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import av

from .codecs import mode_label, select_codecs
from .mapping import MAPPING
from .publish import publish
from collect.telemetry import SIGNALS
from train.observations import selected_units, vector_columns
from .raw import image_key, inspect_batch, manifest

REPO = "local/armvla"
DEFAULT_ROBOT_TYPE = "single_arm_7d"


def features(source, units):
    vectors = {k: dict(dtype="float32", shape=(len(source.names),), names=source.names)
               for k in vector_columns(units).values()}
    return {**vectors, **{image_key(c): dict(dtype="video", shape=source.shapes[c],
                                          names=["height", "width", "channels"]) for c in source.shapes}}


def write_dataset(root, sources, report, decoder, encoder, progress):
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from .writer import write_sources

    meta = LeRobotDatasetMetadata.create(repo_id=REPO, root=root, fps=report["fps"],
                                         robot_type=report["robot_type"],
                                         features=features(sources[0], report["telemetry_units"]))
    timings = write_sources(meta, sources, report, decoder, encoder, progress)
    (root / MAPPING).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return timings


def convert(raw, output=None, episodes=None, fps=20, dry_run=False, robot_type=DEFAULT_ROBOT_TYPE, progress=None,
            *, cpu=False, on_mode=None, on_timing=None, telemetry=SIGNALS):
    units = selected_units(telemetry)
    raw = Path(raw).resolve(strict=True)
    if not robot_type.strip():
        raise ValueError("empty robot_type")
    if not dry_run:
        if output is None:
            raise ValueError("--output is required unless --dry-run")
        output = Path(output).absolute()
        if os.path.lexists(output):
            raise FileExistsError(f"refusing to overwrite {output}")
        output = output.resolve()
        if output.is_relative_to(raw):
            raise ValueError("output must be outside the RAW tree")
    sources = inspect_batch(raw, episodes, fps, check_video=dry_run)
    report = manifest(sources, fps, robot_type, units)
    if not dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        decoder, encoder = select_codecs(sources, fps, cpu)
        while True:
            if on_mode:
                on_mode(mode_label(decoder, encoder))
            with tempfile.TemporaryDirectory(dir=output.parent, prefix=".lerobot-") as temp:
                root = Path(temp) / "dataset"
                try:
                    timings = write_dataset(root, sources, report, decoder, encoder, progress)
                except (av.FFmpegError, RuntimeError, ValueError) as exc:
                    if not decoder and encoder.vcodec == "h264":
                        raise
                    if on_mode:
                        on_mode(f"硬件处理失败，使用 CPU 重新转换 · {str(exc)[:200]}")
                    decoder, encoder = select_codecs(sources, fps, cpu=True)
                    continue
                if on_timing:
                    on_timing(timings)
                publish(root, output)
                break
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="raw", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episode", dest="episodes", action="append", help="repeat for multiple ids")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--robot-type", default=DEFAULT_ROBOT_TYPE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--telemetry", nargs="*", choices=SIGNALS, default=SIGNALS,
                        help="Optional observations to export (default: all, empty: positions only)")
    parser.add_argument("--cpu", action="store_true", help="Force software decoding and encoding")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        report = convert(**vars(args), on_mode=lambda mode: print(mode, file=sys.stderr, flush=True))
    except Exception as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
