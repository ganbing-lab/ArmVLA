"""Complete action windows from an ArmVLA export, split by original demonstration."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from train.convert.validate import require
from train.evaluation.data import Dataset
from train.observations import ACTION, STATE

from .inputs import observation, open_export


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


def split_windows(records, steps, holdout, *, plan=None):
    """Keep absolute reader offsets even for excluded sources and short test clips."""
    sources = list(dict.fromkeys(rec["source"] for rec in records if rec["test_only"] is False))
    require(sources, "没有正式录制，测试片段不能用于训练")
    if plan is None:
        if holdout is None:
            holdout = min(1, len(sources) - 1)
        require(0 <= holdout < len(sources), "至少保留一条训练源轨迹")
        held = sources[len(sources)-holdout:]
        training = set(sources) - set(held)
    else:
        require(holdout is None, "不能同时指定 --plan 和 --holdout")
        require(plan["mode"] == "holdout" and plan["training_sources"], "评估计划没有正式训练来源")
        require(plan["options"]["horizon"] <= steps, f"评估计划长度不能超过 {steps} 步")
        held = plan["evaluation_sources"]
        training = set(plan["training_sources"])
    evaluating = set(held)
    train, valid, frames = [], [], []
    end = 0
    for rec in records:
        start, end = end, end + rec["frames"]
        if rec["test_only"] is not False:
            continue
        windows = range(start, end - steps + 1)
        if rec["source"] in training:
            require(windows, f"训练片段 {rec['episode_index']} 不足 {steps} 帧，请先筛选")
            train.extend(windows)
            frames.extend(range(start, end))
        elif rec["source"] in evaluating:
            # Full replay scores the tail too. Sampled MAE only uses complete windows.
            valid.extend(windows)
    require(train, "没有可训练的完整动作窗口")
    return train, valid, frames, held


def stats(values):
    return {"mean": values.mean(0).tolist(), "scale": values.std(0, correction=0).clamp_min(1e-5).tolist()}


def normalize(values, params, inverse=False):
    mean = values.new_tensor(params["mean"])
    scale = values.new_tensor(params["scale"])
    return values * scale + mean if inverse else (values - mean) / scale


class Windows:
    def __init__(self, root, cameras, steps, holdout, *, plan=None):
        # Use the same recording identities, shard metadata and dataset ID as train.evaluation.
        dataset = self.dataset = Dataset(root)
        if plan is not None:
            dataset.verify(plan)
        records = dataset.records
        self.steps = steps
        self.train, self.valid, frames, held = split_windows(records, steps, holdout, plan=plan)
        self.plan = plan
        if held and plan is None:
            self.plan = dataset.split(horizon=steps, holdout=held)
        self.reader, _ = open_export(dataset.root, cameras, mapping=dataset.export.mapping)
        table = self.reader.hf_dataset.data
        states = torch.tensor(table.column(STATE).to_pylist(), dtype=torch.float32)
        self.actions = torch.tensor(table.column(ACTION).to_pylist(), dtype=torch.float32)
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
        self.meta = dict(names=dataset.names, fps=dataset.fps, holdout_sources=held, cameras=cameras,
                         chunk_size=steps, state=stats(states[frames]), action=stats(self.actions[frames]),
                         dataset_id=dataset.id, plan_id=self.plan["plan_id"] if self.plan else None)

    def inputs(self, samples, camera_map, preprocess):
        data = torch.utils.data.default_collate([observation(s, camera_map, False) for s in samples])
        data[STATE] = normalize(data[STATE], self.meta["state"])
        return preprocess(data)

    def batch(self, indices, camera_map, preprocess):
        data = self.inputs([self.reader.get_item(i) for i in indices], camera_map, preprocess)
        targets = torch.stack([self.actions[i:i+self.steps] for i in indices])
        return data, targets
