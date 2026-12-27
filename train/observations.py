"""LeRobot tensor layout for ST3215 recordings."""

from collect.telemetry import SIGNALS, UNITS

STATE = "observation.state"
ACTION = "action"
TELEMETRY_KEYS = {name: f"observation.{name}" for name in SIGNALS}

VECTOR_COLUMNS = {"state": STATE, "action": ACTION, **TELEMETRY_KEYS}
OBSERVATIONS = (STATE, *TELEMETRY_KEYS.values())


def selected_units(signals):
    """Validate the user's selection, including an explicit empty list, in canonical order."""
    if (not isinstance(signals, (list, tuple)) or not all(isinstance(k, str) and k in UNITS for k in signals)
            or len(set(signals)) != len(signals)):
        raise ValueError("遥测选项只能是 velocity、current、load，不能重复")
    return {k: UNITS[k] for k in SIGNALS if k in signals}


def vector_columns(units, *schemas):
    """The source map, feature table, statistics and physical columns must agree."""
    if not isinstance(units, dict) or units != selected_units(list(units)):
        raise ValueError("导出缺少遥测单位或单位不匹配")
    columns = {field: key for field, key in VECTOR_COLUMNS.items()
               if field not in TELEMETRY_KEYS or field in units}
    for schema in schemas:
        actual = set(VECTOR_COLUMNS.values()).intersection(schema)
        if actual != set(columns.values()):
            mismatch = sorted(actual.symmetric_difference(columns.values()))
            raise ValueError(f"导出特征与清单不符 · {', '.join(mismatch)}")
    return columns


def training_episode_indices(root):
    """Limit model training to non-test episodes. Validation still covers the whole dataset."""
    from pathlib import Path
    from .convert.mapping import read_mapping

    report = read_mapping(Path(root))
    indices = [row["episode_index"] for row in report["episodes"] if row["test_only"] is False]
    if not indices:
        raise ValueError("数据集仅用于测试流程，没有可训练片段")
    return indices


def load_training_dataset(root):
    """Open the locally validated, non-test subset, including only its exported signals."""
    from pathlib import Path
    from lerobot.datasets import LeRobotDataset
    from .convert.to_lerobot import REPO

    root = Path(root).resolve(strict=True)
    return LeRobotDataset(REPO, root=root, episodes=training_episode_indices(root),
                          video_backend="pyav", token=False)


def observation_keys(features):
    """Derive a stable model layout from a dataset's selected features."""
    if STATE not in features:
        raise ValueError("Missing observation.state")
    return tuple(key for key in OBSERVATIONS if key in features)


def lingbot_configs(features):
    """Select the matching state groups in the optional LingBot draft without editing the YAML."""
    from pathlib import Path
    import yaml

    folder = Path(__file__).parent / "configs"
    config = yaml.safe_load((folder / "train_config.yaml").read_text(encoding="utf8"))
    robot = yaml.safe_load((folder / "robot_config.yaml").read_text(encoding="utf8"))
    keys = observation_keys(features)
    states, joints = [], []
    for row, size in zip(robot["states"], config["data"]["joints"], strict=True):
        (spec,) = row.values()
        (source,) = spec["origin_keys"]
        if source.keys() <= set(keys):
            states.append(row)
            joints.append(size)
    robot["states"] = states
    config["data"]["joints"] = joints
    return config, robot


def pack_observation(batch, *, keys=None, stats=None):
    """Pack unbatched or batched observations, optionally standardizing each feature.

    Defaults to the available observations in position, velocity, current, load order.
    Pass keys from the training dataset to enforce that layout on later batches.
    """
    import torch

    selected = observation_keys(batch) if keys is None else tuple(keys)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select at least one observation without duplicates")
    tensors = []
    for key in selected:
        if key not in OBSERVATIONS or key not in batch:
            raise ValueError(f"Unavailable observation: {key}")
        x = batch[key]
        if (not isinstance(x, torch.Tensor) or x.dtype != torch.float32 or x.shape[-1:] != (7,)
                or (tensors and x.shape != tensors[0].shape)):
            raise ValueError(f"Expected matching float32 tensors ending in 7: {key}")
        if stats is not None:
            mean, std = (torch.as_tensor(stats[key][field], device=x.device, dtype=x.dtype)
                         for field in ("mean", "std"))
            if mean.shape != (7,) or std.shape != (7,) or (std < 0).any() or not std.isfinite().all():
                raise ValueError(f"Invalid statistics: {key}")
            x = (x - mean) / std.clamp_min(1e-6)
        if not x.isfinite().all():
            raise ValueError(f"Non-finite observation: {key}")
        tensors.append(x)
    return torch.cat(tensors, dim=-1)
