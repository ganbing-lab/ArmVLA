"""Offline LeRobot v3 writer. A physical video spans one RAW source, not one action window."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from fractions import Fraction
from time import perf_counter

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import DEFAULT_QUANTILES, auto_downsample_height_width, compute_episode_stats
from lerobot.datasets.feature_utils import get_hf_features_from_features

from train.observations import vector_columns
from .raw import image_key, selected_frames


def rgb_stats(hist):
    """Exact uint8 moments and empirical quantiles on LeRobot's spatial sample grid."""
    count = hist[0].sum()
    levels = np.arange(256, dtype=np.float64)
    mean = hist @ levels / count
    std = np.sqrt(np.maximum(hist @ (levels ** 2) / count - mean ** 2, 0))
    cdf = hist.cumsum(axis=1)
    stats = dict(min=hist.astype(bool).argmax(axis=1), max=255-hist[:, ::-1].astype(bool).argmax(axis=1),
                 mean=mean, std=std)
    for q in DEFAULT_QUANTILES:
        stats[f"q{int(q*100):02d}"] = (cdf >= q * count).argmax(axis=1)
    return {k: v[:, None, None] / 255 for k, v in stats.items()} | {"count": np.array([count])}


def check_video(path, fps, length, samples):
    """H.264 without B-frames: one packet per presentation timestamp, in order."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        pts = [packet.pts for packet in video.demux(stream) if packet.size]
        if len(pts) != length or any(t is None or abs(t*float(stream.time_base)-i/fps) > 1e-5
                                     for i, t in enumerate(pts)):
            raise ValueError(f"{path}: invalid packet count or timestamps")
        for i, expected in samples.items():
            video.seek(pts[i], stream=stream, backward=True)
            frame = next((f for f in video.decode(stream) if f.pts == pts[i]), None)
            if frame is None or frame.is_corrupt:
                raise ValueError(f"{path}: cannot decode sample {i}")
            actual = frame.to_ndarray(format="rgb24")[::4, ::4]
            if actual.shape != expected.shape or np.abs(actual.astype(np.int16) - expected).mean() >= 12:
                raise ValueError(f"{path}: RGB mismatch at frame {i}")


def encode_camera(source, camera, path, fps, decoder, encoder, advance):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width, _ = source.shapes[camera]
    rows = (row for segment in source.segments for row in segment)
    frames = selected_frames(source, camera, rows, decoder, native=True)
    length = sum(map(len, source.segments))
    samples, statistics, timing = {}, [], Counter()
    index = 0
    unit = Fraction(1, fps)
    with closing(frames), av.open(str(path), "w") as output:
        stream = output.add_stream(encoder.vcodec, fps, options=encoder.get_codec_options(3, as_strings=True))
        stream.width, stream.height, stream.pix_fmt = width, height, encoder.pix_fmt
        stream.time_base = unit
        for segment in source.segments:
            hist = np.zeros((3, 256), dtype=np.int64)
            for _ in segment:
                start = perf_counter()
                frame = next(frames)
                rgb = frame.to_ndarray(format="rgb24")
                timing["decode"] += perf_counter() - start
                start = perf_counter()
                for channel, pixels in enumerate(auto_downsample_height_width(rgb.transpose(2, 0, 1))):
                    hist[channel] += np.bincount(pixels.ravel(), minlength=256)
                if index in (0, length // 2, length - 1):
                    samples[index] = rgb[::4, ::4].copy()
                timing["stats"] += perf_counter() - start
                start = perf_counter()
                # Keep the native YUV path. Remove input picture-type hints and use the training clock.
                frame = frame.reformat(format=encoder.pix_fmt)
                frame.pict_type = av.video.frame.PictureType.NONE
                frame.time_base, frame.pts = unit, index
                output.mux(stream.encode(frame))
                timing["encode"] += perf_counter() - start
                index += 1
                if advance and index % 25 == 0 and index < length:
                    advance(index)
            statistics.append(rgb_stats(hist))
        start = perf_counter()
        if next(frames, None) is not None:
            raise ValueError("Unconsumed training samples")
        timing["decode"] += perf_counter() - start
        start = perf_counter()
        output.mux(stream.encode())
    timing["encode"] += perf_counter() - start
    start = perf_counter()
    check_video(path, fps, length, samples)
    timing["check"] += perf_counter() - start
    return statistics, timing


def write_table(meta, source, shard, stats, vectors):
    """One Parquet row group per logical episode, with source-relative video offsets."""
    schema = get_hf_features_from_features(meta.features).arrow_schema
    path = meta.root / meta.data_path.format(**shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    tables = []
    with pq.ParquetWriter(path, schema, compression="snappy") as writer:
        for i, rows in enumerate(source.segments):
            n = len(rows)
            ep = meta.total_episodes
            indices = np.arange(n, dtype=np.int64)
            columns = {key: np.asarray([r[field] for r in rows], dtype=np.float32)
                       for field, key in vectors.items()}
            columns.update(index=indices + meta.total_frames, episode_index=np.full(n, ep, dtype=np.int64),
                           frame_index=indices, timestamp=(indices / meta.fps).astype(np.float32),
                           task_index=np.full(n, meta.get_task_index(source.task), dtype=np.int64))
            table = pa.Table.from_pydict({k: v.tolist() if v.ndim == 2 else v for k, v in columns.items()},
                                         schema=schema)
            writer.write_table(table, row_group_size=n)
            tables.append(table)
            summary = compute_episode_stats(columns, meta.features)
            fields = {"data/" + k: v for k, v in shard.items()}
            for key, values in stats.items():
                summary[key] = values[i]
                video = dict(**shard, from_timestamp=offset/meta.fps, to_timestamp=(offset+n)/meta.fps)
                fields.update({f"videos/{key}/{k}": v for k, v in video.items()})
            meta.save_episode(ep, n, [source.task], summary, fields)
            offset += n
    with pq.ParquetFile(path) as saved:
        if saved.num_row_groups != len(tables) or any(
                not table.equals(saved.read_row_group(i)) for i, table in enumerate(tables)):
            raise ValueError(f"{path}: Parquet readback mismatch")


def write_sources(meta, sources, report, decoder, encoder, progress):
    timing = Counter()
    total = report["total_frames"]
    try:
        vectors = vector_columns(report["telemetry_units"], meta.features)
        meta.save_episode_tasks(list(dict.fromkeys(s.task for s in sources)))
        with ThreadPoolExecutor(max_workers=min(4, len(meta.video_keys))) as pool:
            for number, source in enumerate(sources):
                chunk, file = divmod(number, meta.chunks_size)
                shard = dict(chunk_index=chunk, file_index=file)
                jobs, stats = {}, {}

                def advance(i):
                    progress("", meta.total_frames + i, total)

                for camera in source.shapes:
                    key = image_key(camera)
                    path = meta.root / meta.video_path.format(video_key=key, **shard)
                    callback = advance if progress and not jobs else None
                    jobs[key] = pool.submit(encode_camera, source, camera, path, meta.fps, decoder, encoder, callback)
                for key, job in jobs.items():
                    stats[key], times = job.result()
                    timing.update(times)
                start = perf_counter()
                if number == 0:
                    meta.update_video_info(video_encoder=encoder)
                write_table(meta, source, shard, stats, vectors)
                timing["write"] += perf_counter() - start
                if progress:
                    progress(source.path.name, meta.total_frames, total)
    finally:
        meta.finalize()
    return timing
