"""Read ORCA RAW v2 and the paired v3.0 export without loading a training stack."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from collect.services.validation import inspect_streams
from collect.timestamps import (joint_names, load_commands, load_frame_timestamps,
                                load_joint_table, nearest_index, training_indices)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local(root, name):
    path = (root / name).resolve()
    require(path.is_relative_to(root) and path.is_file(), f"文件缺失或路径越界 · {name}")
    return path


def rows(root, directory):
    files = sorted((root / directory).glob("*/*.parquet"))
    require(files, f"缺少 {directory} 分片")
    for file in files:
        yield from pq.ParquetFile(local(root, file)).read().to_pylist()


@dataclass
class Clip:
    source: str
    task: str = ""
    outcome: str = "unknown"
    segment: int = 0
    series: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    media: dict = field(default_factory=dict)
    video_counts: dict = field(default_factory=dict)

    def check(self, valid, message):
        if not valid:
            self.errors.append(message)

    def summary(self):
        return dict(source=self.source, task=self.task, segment=self.segment,
                    count=len(self.series.get("time", [])), errors=self.errors)


class Export:
    def __init__(self, root):
        self.root = root
        self.mapping = read(local(root, "orca.json"))
        self.info = read(local(root, "meta/info.json"))
        self.records = self.mapping["episodes"]
        self.fps = self.info["fps"]
        require(self.info["codebase_version"] == "v3.0" and self.fps == self.mapping["fps"]
                and type(self.fps) is int and self.fps > 0, "数据版本或帧率不匹配")
        self.episodes = list(rows(root, "meta/episodes"))
        self.tasks = {r["task_index"]: r["task"] for r in
                      pq.ParquetFile(local(root, "meta/tasks.parquet")).read().to_pylist()}
        require(len(self.episodes) == len(self.records) == self.info["total_episodes"]
                and len(self.tasks) == self.info["total_tasks"], "轨迹数或任务数不匹配")
        self.cameras = [k.removeprefix("observation.images.") for k, v in self.info["features"].items()
                        if k.startswith("observation.images.") and v["dtype"] == "video"]
        self.data = {}
        self.segments = {}
        self.video_counts = {}
        for record in self.records:
            self.segments.setdefault(record["source"], []).append(record["segment"])
        start = 0
        for i, (ep, record) in enumerate(zip(self.episodes, self.records)):
            require(i == ep["episode_index"] == record["episode_index"]
                    and start == ep["dataset_from_index"]
                    and ep["length"] == record["frames"] > 0, f"片段 {i} 索引异常")
            # Shared MP4 offsets include every episode, even those missing their RAW input.
            for camera in self.cameras:
                key = "videos/observation.images." + camera
                shard = (key, ep[key + "/chunk_index"], ep[key + "/file_index"])
                first = self.video_counts.get(shard, 0)
                end = first + ep["length"]
                require(abs(ep[key + "/from_timestamp"] * self.fps - first) < .01
                        and abs(ep[key + "/to_timestamp"] * self.fps - end) < .01,
                        f"片段 {i} · {camera} 视频分片偏移异常")
                self.video_counts[shard] = end
            start += ep["length"]
            require(start == ep["dataset_to_index"], f"片段 {i} 边界异常")
        require(start == self.info["total_frames"] == self.mapping["total_frames"], "总样本数异常")

    def path(self, ep, key):
        pattern = self.info["data_path" if key == "data" else "video_path"]
        return local(self.root, pattern.format(chunk_index=ep[key + "/chunk_index"],
                                              file_index=ep[key + "/file_index"],
                                              video_key=key.removeprefix("videos/")))

    def compare(self, clip, i, record, selected):
        ep, series = self.episodes[i], clip.series
        path = self.path(ep, "data")
        if path not in self.data:
            table = pq.ParquetFile(path).read()
            for col in ("observation.state", "action"):
                feature = self.info["features"][col]
                require(feature["dtype"] == "float32" and feature["shape"] == [7]
                        and table.schema.field(col).type == pa.list_(pa.float32(), 7),
                        f"{col} 类型或维度异常")
            self.data[path] = table.to_pylist()
        start, end = ep["dataset_from_index"], ep["dataset_to_index"]
        data = [r for r in self.data[path] if start <= r["index"] < end]
        require(len(data) == len(selected), "Parquet 样本数量不符")
        for n, row in enumerate(data):
            require(row["episode_index"] == i and row["frame_index"] == n
                    and row["index"] == n + start and abs(row["timestamp"] - n/self.fps) < 1e-4,
                    f"第 {n} 帧索引或时间戳异常")
        clip.check(all(self.tasks[r["task_index"]] == clip.task for r in data)
                   and record["task"] == clip.task, "任务文本不匹配")
        for typ, column in (("state", "observation.state"), ("action", "action")):
            values = np.asarray([r[column] for r in data])
            raw = np.asarray(series[typ], dtype=np.float32)
            require(values.shape == raw.shape and np.isfinite(values).all(), f"{column} 数值无效")
            require(self.info["features"][column]["names"] == series["names"], "关节名或顺序不匹配")
            clip.check(np.array_equal(raw, values), f"{column} 与 RAW 不一致")
            series["lr_" + typ] = values.tolist()
        for c in series["cameras"]:
            w, h = series["shape"][c]
            feature = self.info["features"]["observation.images." + c]
            require(feature["shape"] == [h, w, 3], f"{c} 视频元数据尺寸不符")
            key = "videos/observation.images." + c
            first = round(ep[key + "/from_timestamp"] * self.fps)
            clip.media["lr", c] = self.path(ep, key), range(first, first + len(data))
            shard = (key, ep[key + "/chunk_index"], ep[key + "/file_index"])
            clip.video_counts[c] = self.video_counts[shard]


def load_clip(raw, export, i, record):
    name = record["source"]
    clip = Clip(name, segment=record.get("segment", 0))
    try:
        path = (raw / name).resolve()
        require(path.parent == raw and path.name.startswith("episode_") and path.name == name,
                "源轨迹路径无效")
        meta = read(local(path, "meta.json"))
        require(isinstance(meta["language"], str), "无效任务文本")
        clip.task = meta["language"]
        success = meta.get("success")
        require(success is None or isinstance(success, bool), "任务结果字段无效")
        clip.outcome = {True: "success", False: "failure", None: "unknown"}[success]
        quality = read(local(path, "quality.json"))
        config_path = local(path, "config.json")
        config = read(config_path)
        sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
        clip.check(meta["schema_version"] == 2 and meta["episode_id"] == name, "RAW 版本或 ID 不符")
        clip.check(meta["config_sha256"] == sha, "配置快照摘要不符")
        clip.check(quality["valid"] is True and not quality.get("errors"), "采集质检未通过")
        clip.check(meta["training_candidate"] is True, "非训练候选")
        clip.check(bool(clip.task.strip()), "缺少任务指令")
        require(meta["joint_sample_source"] == "encoder"
                and config.get("recording", {}).get("read_executor_feedback", True) is True,
                "无真实编码器反馈")
        cameras = meta["cameras"]
        require(isinstance(cameras, list) and cameras and "joints" not in cameras
                and len(cameras) == len(set(cameras))
                and all(re.fullmatch(r"[\w-]+", c) for c in cameras), "相机名称无效")
        clip.check(meta.get("motion_file") == "motion.csv" and meta.get("timestamp_files") ==
                   {c: f"{c}_frames.csv" for c in cameras}, "采集文件映射不符")
        local(path, "joints.csv")
        local(path, "motion.csv")
        joints, states = load_joint_table(path)
        commands, targets = load_commands(path, joints)
        require(len(joints) == meta["num_frames"] > 0, "关节行数异常")
        times = {c: load_frame_timestamps(local(path, c + "_frames.csv"), strict=True) for c in cameras}
        require(math.isfinite(quality["duration_sec"]) and quality["duration_sec"] > 0,
                "采集时长异常")
        policy = config.get("recording", {})
        clip.check(meta.get("duration_sec") == round(joints[-1], 3), "关节时长不符")
        for key in ("max_step_rad", "max_gap_sec", "min_overlap_ratio", "min_fps_ratio"):
            value = policy.get(key, 1)
            require(math.isfinite(value) and value > 0 and (not key.endswith("ratio") or value <= 1),
                    f"无效质检参数 {key}")
        for rate in (meta["fps"], *(config["cameras"][c]["fps"] for c in cameras)):
            require(math.isfinite(rate) and rate > 0, "采集帧率异常")
        limit = policy.get("max_gap_sec", .25)
        require(all(0 < b-a <= limit for a, b in zip(commands, commands[1:])),
                "指令时间戳中断或重复")
        report = inspect_streams(joints, times, quality["duration_sec"], meta["fps"],
                                 config.get("recording", {}), config["cameras"])
        clip.errors.extend(report["errors"])
        accepted = sum(1 for _ in training_indices(joints, commands, times, meta["fps"]))
        clip.check(accepted > 0 and quality.get("training_rows") == accepted, "采集质检样本数不符")
        for c in cameras:
            require(len(times[c]) == meta["frame_counts"][c] > 0, f"{c} 帧数不符")
        if export:
            require(set(cameras) == set(export.cameras), "两份数据相机列表不一致")
            clip.check(record.get("outcome") == clip.outcome, "导出时任务结果不符")
            clip.check(record["config_sha256"] == sha, "导出时配置摘要不符")
            fps = export.fps
            grid = list(training_indices(joints, commands, times, fps))
            segments = []
            for item in grid:
                if not segments or not math.isclose(item[0]-segments[-1][-1][0], 1/fps, abs_tol=1e-8):
                    segments.append([])
                segments[-1].append(item)
            require(export.segments[name] == list(range(len(segments))),
                    "源轨迹片段缺失、重复或顺序错误")
            selected = segments[clip.segment]
            require(len(selected) == record["frames"]
                    and abs(selected[0][0]-record["grid_start"]) < 1e-6
                    and abs(selected[-1][0]-record["grid_end"]) < 1e-6, "RAW 时间段不匹配")
        else:
            fps = None
            selected = [(t, j, j, {c: nearest_index(t, times[c]) for c in cameras})
                        for j, t in enumerate(joints)]
        series = dict(names=joint_names(config), gap_limit=limit, cameras=cameras, streams=report["streams"],
                      time=[t-selected[0][0] for t, *_ in selected],
                      grid=[t for t, *_ in selected], fps=fps,
                      state=[states[j] for _, j, _, _ in selected],
                      action=[targets[k] for _, _, k, _ in selected],
                      feedback=[joints[j] for _, j, _, _ in selected],
                      command=[commands[k] for _, _, k, _ in selected],
                      camera_time={}, shape={}, frames={})
        for c in cameras:
            indices = [r[3][c] for r in selected]
            clip.media["raw", c] = local(path, c + ".mp4"), indices
            series["camera_time"][c] = [times[c][j] for j in indices]
            series["frames"][c] = indices
            cfg = config["cameras"][c]
            series["shape"][c] = [cfg["width"], cfg["height"]]
        json.dumps(report["streams"], allow_nan=False)
        clip.series = series
        if export:
            export.compare(clip, i, record, selected)
    except (OSError, LookupError, AttributeError, TypeError, ValueError, ArithmeticError) as exc:
        clip.errors.append(str(exc) or type(exc).__name__)
        clip.series.clear()
    return clip


def load(raw, dataset=None):
    raw = Path(raw).resolve(strict=True)
    export = Export(Path(dataset).resolve(strict=True)) if dataset else None
    records = export.records if export else [dict(source=p.name)
                                            for p in sorted(raw.glob("episode_*")) if p.is_dir()]
    require(records, "没有找到轨迹")
    return [load_clip(raw, export, i, r) for i, r in enumerate(records)]
