"""Offline export. Run from the repository root with python -m train.convert.to_lerobot."""

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sys
import tempfile

import av
import numpy as np

from .codecs import mode_label, select_codecs
from .publish import publish
from .raw import ACTION, STATE, finish_frames, image_key, inspect_batch, manifest, selected_frames

REPO = "local/orca"
MAPPING = "orca.json"


def features(source):
    vectors = {k: dict(dtype="float32", shape=(len(source.names),), names=source.names)
               for k in (STATE, ACTION)}
    return {**vectors, **{image_key(c): dict(dtype="video", shape=source.shapes[c],
                                          names=["height", "width", "channels"]) for c in source.shapes}}


def write_dataset(root, sources, report, decoder, encoder, progress=None):
    from .streaming import OfflineDataset

    ds = OfflineDataset.create(
        repo_id=REPO, root=root, fps=report["fps"], robot_type=report["robot_type"],
        features=features(sources[0]), video_backend="pyav",
        rgb_encoder=encoder, streaming_encoding=True, encoder_drop_on_full=False, encoder_queue_maxsize=8,
        # Bound remux work when appending many short segments to a physical MP4.
        video_files_size_in_mb=16 if len(report["episodes"]) > 16 else None,
        encoder_threads=3,
    )
    saved = 0
    try:
        for source in sources:
            with ExitStack() as stack:
                images = {c: stack.enter_context(closing(selected_frames(
                    source, c, (row for segment in source.segments for row in segment), decoder
                ))) for c in source.shapes}
                for segment in source.segments:
                    for row in segment:
                        ds.add_frame({
                            STATE: np.asarray(row["state"], dtype=np.float32),
                            ACTION: np.asarray(row["action"], dtype=np.float32),
                            **{image_key(c): next(images[c]) for c in source.shapes},
                            "task": source.task,
                        })
                        saved += 1
                        if progress and saved % 25 == 0 and saved < report["total_frames"]:
                            progress("", saved, report["total_frames"])
                    ds.save_episode(parallel_encoding=False)
                finish_frames(images)
                if progress:
                    progress(source.path.name, saved, report["total_frames"])
    finally:
        ds.finalize()
    (root / MAPPING).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def convert(raw, output=None, episodes=None, fps=20, dry_run=False, robot_type="orca_arm", progress=None,
            *, cpu=False, on_mode=None):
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
    sources = inspect_batch(raw, episodes, fps)
    report = manifest(sources, fps, robot_type)
    if not dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        decoder, encoder = select_codecs(sources, fps, cpu)
        while True:
            if on_mode:
                on_mode(mode_label(decoder, encoder))
            with tempfile.TemporaryDirectory(dir=output.parent, prefix=".orca-") as temp:
                root = Path(temp) / "dataset"
                try:
                    write_dataset(root, sources, report, decoder, encoder, progress)
                except (av.FFmpegError, RuntimeError, ValueError) as exc:
                    if not decoder and encoder.vcodec == "h264":
                        raise
                    if on_mode:
                        on_mode(f"硬件处理失败，使用 CPU 重新转换 · {str(exc)[:200]}")
                    decoder, encoder = select_codecs(sources, fps, cpu=True)
                    continue
                publish(root, output)
                break
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="raw", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--episode", dest="episodes", action="append", help="repeat for multiple ids")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--robot-type", default="orca_arm")
    parser.add_argument("--dry-run", action="store_true")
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
