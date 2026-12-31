"""Verify a local LeRobotDataset against its RAW v2 sources, including video and padding."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .mapping import read_mapping
from train.observations import ACTION, observation_keys, pack_observation, vector_columns
from .raw import finish_frames, image_key, inspect_batch, manifest, selected_frames
from .to_lerobot import REPO, features


def require(condition, message):
    if not condition:
        raise ValueError(message)


def references(sources):
    episode = 0
    for source in sources:
        images = {c: selected_frames(source, c, (r for s in source.segments for r in s))
                  for c in source.shapes}
        try:
            for rows in source.segments:
                for i in range(len(rows)):
                    yield episode, source.task, rows, i, {c: next(images[c]) for c in source.shapes}
                episode += 1
            finish_frames(images)
        finally:
            for stream in images.values():
                stream.close()


def check_stats(ds, vectors, cameras):
    for key in (*vectors, *(image_key(c) for c in cameras)):
        stats = ds.meta.stats[key]
        require(stats["count"].item() > 0, f"{key}: empty stats")
        shape = (7,) if key in vectors else (3, 1, 1)
        for name in ("min", "max", "mean", "std"):
            value = stats[name]
            require(value.shape == shape and np.isfinite(value).all(), f"{key}: invalid {name}")
        require((stats["std"] >= 0).all(), f"{key}: negative std")
        require((stats["min"] <= stats["mean"] + 1e-6).all()
                and (stats["mean"] <= stats["max"] + 1e-6).all(), f"{key}: inconsistent mean")
        if key in vectors:
            data = np.asarray(vectors[key], dtype=np.float32).astype(np.float64)
            require(stats["count"].item() == len(data), f"{key}: incorrect count")
            for name in ("min", "max", "mean", "std"):
                np.testing.assert_allclose(stats[name], getattr(data, name)(axis=0),
                                           atol=2e-5, err_msg=f"{key}.{name}")
        else:
            require(stats["min"].min() >= 0 and stats["max"].max() <= 1, f"{key}: RGB range")


def check_local_shards(root, records, windows, units):
    """Check the same local reader used by LeRobot before its Hub fallback can run."""
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    import pyarrow.parquet as pq
    from .streaming import BatchVideoReader

    for name in ("meta/info.json", "meta/tasks.parquet", "meta/stats.json"):
        require((root / name).is_file(), f"missing {name}")
    require(any((root / "meta/episodes").glob("*/*.parquet")), "missing episode metadata")
    meta = LeRobotDatasetMetadata(REPO, root=root, token=False)
    require(meta.storage_format == "lerobot", "expected local Parquet and MP4")
    require(meta.total_episodes == len(records) == len(meta.episodes), "episode metadata count")
    offset = 0
    for i, record in enumerate(records):
        ep = meta.episodes[i]
        end = offset + record["frames"]
        require(ep["episode_index"] == i and ep["length"] == record["frames"]
                and ep["dataset_from_index"] == offset and ep["dataset_to_index"] == end,
                f"episode {i}: metadata bounds")
        offset = end
    reader = BatchVideoReader(meta=meta, root=root, episodes=None, tolerance_s=1e-4,
                              video_backend="pyav", delta_timestamps=windows, image_transforms=None)
    for name in reader.get_episodes_file_paths():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and path.is_file(), f"missing or external shard: {name}")
        if path.suffix == ".parquet":
            schema = pq.read_schema(path)
            vector_columns(units, schema.names)
    require(reader.try_load(), "local dataset is incomplete")
    return reader


def validate(raw, dataset, progress=None):
    from lerobot.datasets import LeRobotDataset
    import torch
    from torch.utils.data import DataLoader

    root = Path(dataset).resolve(strict=True)
    report = read_mapping(root)
    fps = report["fps"]
    ids = list(dict.fromkeys(record["source"] for record in report["episodes"]))
    # references() validates every RAW frame, including the tail, in the comparison pass.
    sources = inspect_batch(Path(raw), ids, fps, check_video=False)
    units = report.get("telemetry_units")
    columns = vector_columns(units)
    require(report == manifest(sources, fps, report["robot_type"], units), "RAW mapping mismatch")
    windows = {ACTION: [-1 / fps, 0, 1 / fps]}
    reader = check_local_shards(root, report["episodes"], windows, units)
    ds = LeRobotDataset(repo_id=REPO, root=root, video_backend="pyav", token=False, delta_timestamps=windows)
    ds.reader = reader
    require(ds.meta.info.codebase_version == "v3.0" and ds.fps == fps, "version/fps mismatch")
    require(ds.meta.robot_type == report["robot_type"], "robot_type mismatch")
    require(len(ds) == ds.meta.total_frames == report["total_frames"], "frame count mismatch")
    require(ds.num_episodes == len(report["episodes"]), "episode count mismatch")
    tasks = {s.task: ds.meta.get_task_index(s.task) for s in sources}
    require(set(tasks.values()) == set(range(ds.meta.total_tasks)), "task index mismatch")
    cameras = sources[0].shapes
    require({k for k in ds.features if k.startswith("observation.images.")} ==
            {image_key(c) for c in cameras}, "camera features mismatch")
    vector_columns(units, ds.features, ds.meta.stats)
    keys = observation_keys(ds.features)
    for key, spec in features(sources[0], units).items():
        require(key in ds.features, f"missing feature: {key}")
        actual = ds.features[key]
        require(actual["dtype"] == spec["dtype"] and tuple(actual["shape"]) == spec["shape"]
                and list(actual["names"]) == spec["names"], f"feature mismatch: {key}")

    # Read every frame via the public batched API, including batches spanning boundaries.
    # Limit batch memory for high resolution / multi-camera data.
    pixels = sum(h * w for h, w, _ in cameras.values())
    batch_size = max(1, min(12, 12_000_000 // pixels))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    expected = references(sources)
    vectors = {key: [] for key in columns.values()}
    errors = dict.fromkeys(cameras, 0.0)
    delays = []
    count = 0
    for batch in loader:
        require(all(batch[key].dtype == torch.float32 for key in vectors), "expected float32")
        inputs = pack_observation(batch, keys=keys)
        require(inputs.shape == (len(batch["task"]), 7 * len(keys)), "training input shape")
        for j, task in enumerate(batch["task"]):
            ep, language, rows, i, rgb = next(expected)
            row = rows[i]
            where = f"episode {ep} frame {i}"
            require(task == language and int(batch["task_index"][j]) == tasks[task], f"{where}: task")
            for k, value in (("index", count), ("episode_index", ep), ("frame_index", i)):
                require(int(batch[k][j]) == value, f"{where}: {k}")
            require(np.float32(i / fps) == float(batch["timestamp"][j]), f"{where}: time")
            delay = row["action_timestamp"] - row["state_timestamp"]
            require(delay > 0 and abs(row["action_timestamp"] - row["timestamp"] - 1 / fps)
                    <= 0.5 / fps, f"{where}: command timing")
            delays.append(delay)
            window = [rows[k]["action"] for k in (max(i - 1, 0), i, min(i + 1, len(rows) - 1))]
            for field, key in columns.items():
                vectors[key].append(row[field])
                values = window if key == ACTION else row[field]
                np.testing.assert_array_equal(batch[key][j].numpy(), np.asarray(values, np.float32),
                                              err_msg=f"{where}: {key}")
            require(batch["action_is_pad"][j].tolist() == [i == 0, False, i == len(rows) - 1],
                    f"{where}: invalid window padding")
            for c in cameras:
                image = batch[image_key(c)][j].numpy()
                require(image.shape == (3, *rgb[c].shape[:2]) and image.min() >= 0
                        and image.max() <= 1, f"{where}: {c} shape or range")
                # Lossy H.264, compare in 8-bit units on a spatial grid.
                actual = image[:, ::4, ::4].transpose(1, 2, 0) * 255
                error = float(np.abs(actual - rgb[c][::4, ::4]).mean())
                require(error < 12, f"{where}: {c} RGB mean absolute error {error}")
                errors[c] = max(errors[c], error)
            count += 1
            if progress and (count % 50 == 0 or count == len(ds)):
                progress(count, len(ds))
    require(count == len(ds) and next(expected, None) is None, "incomplete DataLoader traversal")
    check_stats(ds, vectors, cameras)
    return dict(episodes=ds.num_episodes, frames=count, fps=fps, tasks=tasks,
                shapes=report["shapes"], max_rgb_mae=errors, batch_size=loader.batch_size,
                action_delay_ms=[1000 * min(delays), 1000 * max(delays)],
                stats="passed", windows="passed", observation_keys=list(keys), observation_dim=7 * len(keys),
                test_only_sources=[s.display_name for s in sources if s.test_only])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="raw", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        result = validate(**vars(args))
    except Exception as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
