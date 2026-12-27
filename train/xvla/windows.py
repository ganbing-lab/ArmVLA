"""Complete action windows from an ArmVLA export, split by original demonstration."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train.convert.mapping import read_mapping
from train.convert.validate import require

from .inputs import STATE, observation, open_export


def fingerprint(root, files):
    digest = hashlib.sha256()
    # Compare normalized strings, never platform-specific (case-folding) path objects.
    for name in sorted(Path(item).as_posix() for item in files):
        path = root / name
        require(path.is_file() and path.resolve().is_relative_to(root.resolve()), f"缺失或外部文件 {path}")
        digest.update(name.encode())
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def split_windows(records, steps, holdout):
    sources = list(dict.fromkeys(rec["source"] for rec in records))
    if holdout is None:
        holdout = min(1, len(sources) - 1)
    require(0 <= holdout < len(sources), "至少保留一条训练源轨迹")
    held = sources[len(sources)-holdout:]
    train, valid, frames = [], [], []
    start = 0
    for rec in records:
        end = start + rec["frames"]
        is_eval = rec["source"] in held
        require(end - start >= steps, f"片段 {rec['episode_index']} 不足 {steps} 帧，请先筛选")
        (valid if is_eval else train).extend(range(start, end - steps + 1))
        if not is_eval:
            frames.extend(range(start, end))
        start = end
    return train, valid, frames, held


def stats(values):
    return {"mean": values.mean(0).tolist(), "scale": values.std(0, correction=0).clamp_min(1e-5).tolist()}


def normalize(values, params, inverse=False):
    mean = values.new_tensor(params["mean"])
    scale = values.new_tensor(params["scale"])
    return values * scale + mean if inverse else (values - mean) / scale


class Windows:
    def __init__(self, root, cameras, steps, holdout):
        self.reader, info = open_export(root, cameras)
        features = info["features"]
        names = features[STATE]["names"]
        require(features["action"]["shape"] == [7] and features["action"]["dtype"] == "float32"
                and names == features["action"]["names"] and len(set(names)) == 7,
                "需要同顺序的七维状态和绝对动作")
        mapping = read_mapping(root)
        require(mapping["fps"] == info["fps"] and mapping["joint_names"] == names, "来源映射不符")
        records = mapping["episodes"]
        self.steps = steps
        self.train, self.valid, frames, held = split_windows(records, steps, holdout)
        table = self.reader.hf_dataset.data
        states = torch.tensor(table.column(STATE).to_pylist(), dtype=torch.float32)
        self.actions = torch.tensor(table.column("action").to_pylist(), dtype=torch.float32)
        for values in (states, self.actions):
            require(values.shape == (len(self.reader), 7) and torch.isfinite(values).all(),
                    "无效状态或动作")
        indices = np.arange(len(self.reader))
        require(np.array_equal(table.column("index").to_numpy(), indices), "数据集索引不连续")
        offset = 0
        for i, rec in enumerate(records):
            length = rec["frames"]
            for key, expected in (("episode_index", np.full(length, i)), ("frame_index", np.arange(length))):
                require(np.array_equal(table.column(key).slice(offset, length).to_numpy(), expected),
                        f"片段 {i} {key} 不匹配")
            task_ids = table.column("task_index").slice(offset, length).to_numpy()
            require(np.all(task_ids == task_ids[0]), f"片段 {i} 包含多条不一致的指令")
            example = self.reader.get_item(offset)
            require(example["task"].strip() and example["task"] == rec["task"], f"片段 {i} 指令不符")
            offset += length
        files = [f.relative_to(root) for folder in ("meta", "data", "videos")
                 for f in (root / folder).rglob("*") if f.suffix in (".parquet", ".json", ".mp4")]
        self.meta = dict(names=names, fps=info["fps"], holdout_sources=held, cameras=cameras,
                         chunk_size=steps, state=stats(states[frames]), action=stats(self.actions[frames]),
                         data_sha256=fingerprint(root, files),
                         source_sha256=hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest())

    def batch(self, indices, camera_map, preprocess):
        samples = [observation(self.reader.get_item(i), camera_map, False) for i in indices]
        data = torch.utils.data.default_collate(samples)
        data[STATE] = normalize(data[STATE], self.meta["state"])
        targets = torch.stack([self.actions[i:i+self.steps] for i in indices])
        return preprocess(data), targets
