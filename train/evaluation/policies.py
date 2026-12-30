"""Replay only the current observation. Provide a new lightweight policy per segment."""
from contextlib import ExitStack, closing
import json
from pathlib import Path
from time import perf_counter_ns

import av
import numpy as np

from train.observations import STATE
from train.viewer.data import local, require
from .data import Dataset, destination, encode, names


def _object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "JSON 字段重复")
    return obj


def parse(line):
    obj = json.loads(line, object_pairs_hook=_object)
    require(isinstance(obj, dict), "需要 JSON 对象")
    encode(obj)  # Reject non-finite values even in metadata.
    return obj


def load_plan(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def header(plan, *, name, checkpoint, processor, device, training_sources, latency_scope):
    return dict(format="symarm-predictions-v1", plan_id=plan["plan_id"], name=name, checkpoint=checkpoint,
                processor=processor, device=device, training_sources=training_sources,
                latency_scope=latency_scope, joint_names=plan["joint_names"], action="absolute_rad")


def check_header(obj, plan):
    require(obj["format"] == "symarm-predictions-v1" and obj["plan_id"] == plan["plan_id"],
            "预测文件格式或评估计划不匹配")
    require(obj["action"] == "absolute_rad" and obj["joint_names"] == plan["joint_names"],
            "预测动作单位、表示或关节顺序错误")
    for k in ("name", "checkpoint", "processor", "device", "latency_scope"):
        require(isinstance(obj[k], str) and obj[k].strip() and obj[k].isprintable(), f"无效预测元数据 {k}")
    require(names(obj["training_sources"]) and set(obj["training_sources"]) <= set(plan["training_sources"]),
            "声明的本地训练来源与计划冲突，可能包含留出或测试数据")


def action_block(values, horizon):
    if isinstance(values, list):
        require(len(values) == horizon and all(isinstance(step, list) and len(step) == 7
                and all(type(v) in (int, float) for v in step) for step in values),
                f"预测必须为 [{horizon}, 7] 数字数组")
    else:
        require(isinstance(values, np.ndarray) and values.dtype.kind in "iuf", "预测需为数值数组")
    array = np.asarray(values, dtype=np.float64)
    require(array.shape == (horizon, 7) and np.isfinite(array).all()
            and (np.abs(array) <= np.finfo(np.float32).max).all(), f"预测必须为有限 [{horizon}, 7] 数组")
    return array


def _video(path, first, count, shape, fps):
    """Seek in the physical MP4, then require each expected presentation timestamp."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.codec_context.options = {"err_detect": "explode"}
        if first:
            video.seek(round(first / fps / stream.time_base), stream=stream, backward=True)
        index = first
        for frame in video.decode(stream):
            require(not frame.is_corrupt and frame.pts is not None, f"视频损坏 · {path}")
            position = frame.pts * float(stream.time_base) * fps
            if position < first - .01:
                continue
            require(abs(position-index) < .01 and [frame.height, frame.width, 3] == shape,
                    f"视频时间或尺寸不符 · {path} 第 {index} 帧")
            yield frame.to_ndarray(format="rgb24")
            index += 1
            if index == first + count:
                return
        raise ValueError(f"缺失视频帧 · {path} 第 {index} 帧")


def observations(data, index, images):
    """Separate copies keep model-side transforms away from future inputs and targets."""
    episode = data.records[index]
    arrays = data.read(index)
    with ExitStack() as stack:
        readers = {}
        if images:
            for key, spec in data.video_refs[index].items():
                frames = _video(local(data.root, spec["path"]), spec["start"], episode["frames"],
                                data.images[key], data.fps)
                readers[key] = stack.enter_context(closing(frames))
        for t in range(episode["frames"]):
            sample = {k: arrays[k][t].copy() for k in data.keys}
            sample.update({k: next(frames) for k, frames in readers.items()})
            sample.update(task=episode["task"], timestamp=t/data.fps, episode_index=index, frame_index=t)
            yield sample


def run(data, plan, path, factory, *, images, synchronize=None, **metadata):
    """The timer excludes decoding, reset and file I/O. Include GPU synchronization when supplied."""
    horizon = plan["options"]["horizon"]
    info = header(plan, latency_scope="predict", **metadata)
    check_header(info, plan)
    with path.open("x", encoding="utf8") as out:
        out.write(encode(info) + "\n")
        for index in plan["evaluation_episodes"]:
            policy = factory()
            with closing(observations(data, index, images)) as samples:
                for frame, sample in enumerate(samples):
                    if synchronize:
                        synchronize()
                    start = perf_counter_ns()
                    result = policy(sample)
                    if synchronize:
                        synchronize()
                    ms = (perf_counter_ns() - start) / 1e6
                    action = action_block(result, horizon)
                    out.write(encode(dict(episode_index=index, frame_index=frame,
                                          actions=action.tolist(), latency_ms=ms)) + "\n")
    return info


def predict(dataset, plan_path, output, factory, *, name, checkpoint, processor, device,
            training_sources, images=True, synchronize=None):
    """Save predictions from a caller-supplied policy factory without importing any model framework."""
    data = Dataset(dataset)
    plan = load_plan(plan_path)
    data.verify(plan)
    with destination(output, dataset, Path(plan_path).parent) as root:
        run(data, plan, root / "predictions.jsonl", factory, images=images, synchronize=synchronize,
            name=name, checkpoint=checkpoint, processor=processor, device=device, training_sources=training_sources)
    return Path(output) / "predictions.jsonl"


BASELINES = ("hold", "trend")


def baseline(data, plan, name, path):
    require(name in BASELINES, "未知基线")
    horizon = plan["options"]["horizon"]

    def factory():
        offsets = np.arange(1, horizon+1, dtype=np.float64)[:, None]
        previous = None

        def step(sample):
            nonlocal previous
            current = sample[STATE].astype(np.float64)
            delta = 0.0 if name == "hold" or previous is None else current - previous
            previous = current
            return current + offsets * delta

        return step

    return run(data, plan, path, factory, images=False, name=name, checkpoint="builtin-v1",
               processor="position-rad", device="CPU", training_sources=[])
