"""A frozen split of validated, local SymArm LeRobot v3 exports."""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from train.convert.publish import publish
from train.observations import STATE, observation_keys, vector_columns
from train.viewer.data import Export, local, require


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(encode(obj).encode("utf-8")).hexdigest()


def file_digest(path):
    result = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def names(values):
    return (isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values)
            and len(set(values)) == len(values))


@contextmanager
def destination(path, *inputs):
    """Do not publish incomplete or overlapping directories."""
    path = Path(path).absolute()
    if os.path.lexists(path):
        raise FileExistsError(path)
    for source in inputs:
        require(not path.resolve().is_relative_to(Path(source).resolve()), "输出不能放在输入目录内")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        root = Path(tmp) / "result"
        root.mkdir()
        yield root
        publish(root, path)


class Dataset:
    """Use one physical row group per episode, as written by train.convert.writer."""

    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        e = self.export = Export(self.root)
        self.records = e.records
        self.fps = e.fps
        features = e.info["features"]
        self.names = features[STATE]["names"]
        self.keys = list(observation_keys(features))
        self.robot = e.info["robot_type"]
        require(self.records and e.cameras, "没有轨迹或相机")
        require(names(self.names) and len(self.names) == 7 and self.names == e.mapping["joint_names"],
                "关节名称或顺序错误")
        require(isinstance(self.robot, str) and self.robot.strip() and self.robot == e.mapping["robot_type"],
                "本体不匹配")
        for column in e.columns.values():
            feature = features[column]
            require(feature["dtype"] == "float32" and feature["names"] == self.names
                    and feature["shape"] == [7], f"{column} 应为同序七维 float32")
        self.images = {}
        for camera in e.cameras:
            key = "observation.images." + camera
            shape = features[key]["shape"]
            require(len(shape) == 3 and shape[-1] == 3 and all(type(x) is int and x > 0 for x in shape)
                    and e.mapping["shapes"][camera] == shape, f"{camera} 图像规格不符")
            self.images[key] = shape
        self.sources = defaultdict(list)
        self.tables = []
        self.video_refs = []
        ids, file_groups = {}, defaultdict(int)
        files = {local(self.root, "meta/info.json"), local(self.root, "meta/tasks.parquet")}
        if (self.root / "meta/stats.json").exists():
            files.add(local(self.root, "meta/stats.json"))
        files.update(local(self.root, f) for f in (self.root / "meta/episodes").glob("*/*.parquet"))
        for i, (ep, record) in enumerate(zip(e.episodes, e.records, strict=True)):
            self._check_record(i, record, ids)
            file = e.path(ep, "data")
            files.add(file)
            self.tables.append((file, file_groups[file]))
            file_groups[file] += 1
            refs = {}
            for key in self.images:
                video = "videos/" + key
                file = e.path(ep, video)
                files.add(file)
                refs[key] = dict(path=file.relative_to(self.root).as_posix(),
                                 start=round(ep[video + "/from_timestamp"] * self.fps))
            self.video_refs.append(refs)
        for file, count in file_groups.items():
            with pq.ParquetFile(file) as parquet:
                require(parquet.num_row_groups == count, f"{file.name} 行组数量错误")
                schema = parquet.schema_arrow
                vector_columns(e.units, schema.names)
                for col in e.columns.values():
                    require(schema.field(col).type == pa.list_(pa.float32(), 7), f"{col} 表格类型错误")
                for col in ("episode_index", "frame_index", "index", "task_index"):
                    require(pa.types.is_integer(schema.field(col).type), f"{col} 必须为整数")
                require(pa.types.is_floating(schema.field("timestamp").type), "timestamp 必须为浮点数")
        hashes = {file.relative_to(self.root).as_posix(): file_digest(file) for file in sorted(files)}
        self.id = digest([e.mapping, hashes])

    def _check_record(self, i, record, ids):
        name = record["source"]
        require(isinstance(name, str) and name.startswith("episode_") and "/" not in name and "\\" not in name,
                f"片段 {i} 来源错误")
        require(type(record.get("test_only")) is bool, f"{name} 缺少有效的 test_only 测试标识")
        require(isinstance(record["task"], str) and record["task"].strip(), f"{name} 任务错误")
        checksum = record["config_sha256"]
        require(isinstance(checksum, str) and len(checksum) == 64
                and all(c in "0123456789abcdef" for c in checksum), f"{name} 采集配置摘要错误")
        require(record["outcome"] in ("success", "failure", "unknown"), f"{name} 结果错误")
        require(all(type(record[k]) is int for k in ("episode_index", "segment", "frames")),
                f"{name} 索引类型错误")
        group = self.sources[name]
        require(record["segment"] == len(group), f"{name} 片段不连续")
        start, end = record["grid_start"], record["grid_end"]
        require(all(type(x) in (float, int) and math.isfinite(x) for x in (start, end))
                and 0 <= start <= end and abs((end-start) * self.fps - (record["frames"]-1)) < .001,
                f"{name} 网格跨度错误")
        if group:
            prev = self.records[group[-1]]
            require(all(prev.get(k) == record.get(k) for k in
                        ("task", "test_only", "config_sha256", "outcome", "recording_id"))
                    and start > prev["grid_end"], f"{name} 片段重叠或元数据冲突")
        recording = record.get("recording_id")
        if recording is not None:
            require(isinstance(recording, str) and recording.strip() and ids.setdefault(recording, name) == name,
                    f"{name} 录制标识缺失或被多个来源复用")
        group.append(i)

    def read(self, index):
        file, group = self.tables[index]
        with pq.ParquetFile(file) as parquet:
            table = parquet.read_row_group(group)
        ep, record = self.export.episodes[index], self.records[index]
        n = record["frames"]
        require(len(table) == n and not any(col.null_count for col in table.columns),
                f"片段 {index} 行数或空值错误")
        frames = np.arange(n)
        require(np.array_equal(table["index"].to_numpy(), frames + ep["dataset_from_index"])
                and np.all(table["episode_index"].to_numpy() == index)
                and np.array_equal(table["frame_index"].to_numpy(), frames)
                and np.allclose(table["timestamp"].to_numpy(), frames / self.fps, atol=1e-4, rtol=0),
                f"片段 {index} 索引或时间戳错误")
        task_ids = np.unique(table["task_index"].to_numpy())
        require(len(task_ids) == 1 and self.export.tasks[int(task_ids[0])] == record["task"],
                f"片段 {index} 任务不匹配")
        result = {}
        for col in self.export.columns.values():
            values = np.asarray(table[col].to_pylist(), dtype=np.float32)
            require(values.shape == (n, 7) and np.isfinite(values).all(), f"片段 {index} {col} 数值错误")
            result[col] = values
        return result

    def split(self, *, horizon=16, test_only=False, holdout=None, fraction=None, seed=0, tasks=None):
        require(type(horizon) is int and 1 <= horizon <= 4096, "动作块长度须为 1 到 4096")
        require(type(test_only) is bool and type(seed) is int, "分组参数错误")
        require(sum([test_only, holdout is not None, fraction is not None]) <= 1, "请只选择一种分组方式")
        require(tasks is None or (tasks and names(tasks)), "任务筛选为空或重复")
        valid = {s: self.records[idx[0]] for s, idx in self.sources.items()
                 if self.records[idx[0]]["test_only"] is test_only}
        require(valid, "没有流程测试录制" if test_only else "没有正式录制，流程验证请显式使用 --test-only")
        if tasks:
            require(set(tasks) <= {r["task"] for r in valid.values()}, "筛选包含未知任务")
            valid = {s: r for s, r in valid.items() if r["task"] in tasks}
        if test_only:
            selected = sorted(valid)
        elif holdout is not None:
            require(holdout and names(holdout) and set(holdout) <= valid.keys(), "留出来源重复或不属于正式候选")
            selected = sorted(holdout)
        else:
            fraction = .2 if fraction is None else fraction
            require(type(fraction) in (float, int) and math.isfinite(fraction) and 0 < fraction < 1,
                    "留出比例必须在 0 和 1 之间")
            require(len(valid) >= 2, "自动划分需要两个正式来源，可用 --holdout 显式指定独立评估集")
            count = max(1, min(len(valid)-1, round(len(valid)*fraction)))
            selected = sorted(sorted(valid, key=lambda source: digest([seed, source]))[:count])
        training = sorted(valid.keys() - set(selected))
        train_ids = sorted(i for source in training for i in self.sources[source])
        eval_ids = sorted(i for source in selected for i in self.sources[source])
        options = dict(horizon=horizon, test_only=test_only, holdout=sorted(holdout) if holdout else None,
                       fraction=fraction, seed=seed, tasks=sorted(tasks) if tasks else None)
        plan = dict(version=1, dataset_id=self.id, format="v3.0", fps=self.fps, robot_type=self.robot,
                    joint_names=self.names, observation_keys=self.keys, images=self.images,
                    mode="test_only" if test_only else "holdout", options=options,
                    training_sources=training, training_episodes=train_ids, evaluation_sources=selected,
                    evaluation_episodes=eval_ids, excluded_sources=sorted(self.sources.keys() - valid.keys()),
                    evaluation_frames=sum(self.records[i]["frames"] for i in eval_ids))
        return dict(plan, plan_id=digest(plan))

    def verify(self, plan):
        expected = self.split(**plan["options"])
        require(encode(expected) == encode(plan), "计划与数据集不一致，请核对源划分、文件及版本")


def prepare(dataset, output, **options):
    data = Dataset(dataset)
    plan = data.split(**options)
    with destination(output, dataset) as root:
        (root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf8")
        with (root / "observations.jsonl").open("w", encoding="utf8") as stream:
            selected = set(plan["evaluation_episodes"])
            for i, record in enumerate(data.records):
                arrays = data.read(i)
                if i not in selected:
                    continue
                for t in range(record["frames"]):
                    media = {k: dict(path=v["path"], frame=v["start"]+t) for k, v in data.video_refs[i].items()}
                    row = dict(episode_index=i, frame_index=t, task=record["task"], timestamp=t/data.fps,
                               images=media, observation={k: arrays[k][t].tolist() for k in data.keys})
                    stream.write(encode(row) + "\n")
    return plan
