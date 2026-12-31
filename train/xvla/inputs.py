"""Bind a local ArmVLA v3 export to the official X-VLA base camera slots."""
import json

import torch

from train.convert.mapping import read_mapping
from train.convert.raw import image_key
from train.convert.validate import check_local_shards, require
from train.observations import STATE, vector_columns


def open_export(root, cameras, *, mapping=None):
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    require(info["codebase_version"] == "v3.0", "需要 LeRobot v3.0 数据集")
    features = info["features"]
    state = features[STATE]
    require(state["shape"] == [7] and state["dtype"] == "float32", "需要原始单臂七维状态")
    require(len(cameras) == len(set(cameras)) == 2, "需要两路不同的全局和腕部相机")
    for name in cameras:
        key = image_key(name)
        feature = features.get(key, {})
        require(feature.get("dtype") == "video" and feature["shape"][-1] == 3
                and not feature.get("info", {}).get("is_depth_map"), f"缺少 RGB 视频 {key}")

    if mapping is None:
        mapping = read_mapping(root)
    units = mapping.get("telemetry_units")
    # Pre-telemetry exports remain usable for the compute benchmark only.
    if "telemetry_units" not in mapping and all("test_only" not in r for r in mapping["episodes"]):
        units = {}
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    columns = vector_columns(units, features, stats)
    require(mapping["fps"] == info["fps"] and mapping["joint_names"] == state["names"],
            "来源映射的帧率或关节顺序不匹配")
    for key in columns.values():
        spec = features[key]
        require(spec["shape"] == [7] and spec["dtype"] == "float32" and spec["names"] == state["names"],
                f"{key} 需要同序七维 float32")
    reader = check_local_shards(root, mapping["episodes"], None, units)
    require(0 < len(reader) == info["total_frames"] == mapping["total_frames"], "数据集帧数不符")
    return reader, info


def observation(sample, camera_map, simulate_dual):
    """Do not expose ground truth action, task indices or other columns to the model."""
    state = sample[STATE]
    require(state.shape == (7,) and torch.isfinite(state).all(), "关节状态维度或数值无效")
    task = sample["task"]
    require(isinstance(task, str) and task.strip(), "缺少语言指令")
    batch = {STATE: state.repeat(2) if simulate_dual else state, "task": task}
    for slot, key in camera_map.items():
        image = sample[key]
        require(image.ndim == 3 and image.shape[0] == 3, f"{key} 必须为 CHW RGB")
        batch[slot] = image
    return batch


def input_layout(config, cameras, simulate_dual):
    """Identity state normalization lets X-VLA pad either input width internally."""
    from lerobot.configs import NormalizationMode

    require(config.use_proprio and config.max_state_dim >= (14 if simulate_dual else 7),
            "模型未启用状态输入或会截断状态")
    require(config.normalization_mapping["STATE"] == NormalizationMode.IDENTITY,
            "此基准只支持基础模型的 IDENTITY 状态归一化")
    sources = list(cameras)
    if simulate_dual:
        sources.append(cameras[1])
    slots = list(config.image_features)
    require(len(slots) >= len(sources), "权重的 RGB 输入槽不足")
    return {slot: image_key(name) for slot, name in zip(slots, sources)}
