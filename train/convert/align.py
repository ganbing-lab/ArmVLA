"""
视频帧 ↔ 关节数据 时间戳对齐

采集端现在会为每个 episode 按配置写入时间序列，以下以默认配置为例：
    joints.csv              timestamp, j1..j6, gripper        （执行臂实际角度）
    motion.csv              控制周期的指令和操控臂采样（v2）
    telemetry.csv           七路角速度、电流和负载，与 joints.csv 逐行对齐
    chest_frames.csv        frame_index, timestamp            （胸口视频逐帧时间戳）
    wrist_frames.csv        frame_index, timestamp            （腕部视频逐帧时间戳）

各路时间戳都以 episode 起始时刻为零点（time.perf_counter 差值）。
本模块按“最近邻 + 容差”把视频帧匹配到关节样本，替代按帧号硬对齐。

单路诊断示例：
    joint_ts, joints = load_joint_table(ep_dir)
    cam_ts = load_frame_timestamps(ep_dir / 'chest_frames.csv')
    idx = nearest_indices(cam_ts, joint_ts, tolerance=1.5 / fps)
    for fi, ji in enumerate(idx):
        if ji is None:
            continue          # 该帧没有足够近的关节样本，丢弃或插值
        state = joints[ji]
        image = read_video_frame(ep_dir / 'chest.mp4', fi)
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from collect.camera_schema import episode_cameras
from collect.telemetry import load_telemetry
from collect.timestamps import (
    joint_names,
    load_commands,
    training_indices,
    DEFAULT_TOLERANCE,
    coverage,
    load_frame_timestamps,
    load_joint_table,
    nearest_index,
    nearest_indices,
)

__all__ = [
    'training_rows',
    'load_training_data',
    'DEFAULT_TOLERANCE',
    'coverage',
    'load_frame_timestamps',
    'load_joint_table',
    'nearest_index',
    'nearest_indices',
]


@dataclass
class TrainingData:
    meta: dict
    quality: dict
    config: dict
    joint_ts: list[float]
    joints: list[list[float]]
    commands: list[float]
    targets: list[list[float]]
    cameras: dict[str, list[float]]
    telemetry: dict[str, list[list[float]]]

    def rows(self, fps=None):
        if fps is None:
            fps = self.meta['fps']
        emitted = False
        for t, state, action, frames in training_indices(self.joint_ts, self.commands, self.cameras, fps):
            emitted = True
            yield dict(timestamp=t, state=self.joints[state], action=self.targets[action],
                       action_timestamp=self.commands[action], state_timestamp=self.joint_ts[state],
                       frames=frames, test_only=self.meta.get('test_only', False),
                       **{k: values[state] for k, values in self.telemetry.items()})
        if not emitted:
            raise ValueError(f'{fps} Hz 下没有可用训练样本')


def load_training_data(ep_dir):
    """Check the RAW v2 tables once for both preflight and resampling."""
    root = Path(ep_dir)
    meta = json.loads((root / 'meta.json').read_text(encoding='utf8'))
    quality = json.loads((root / 'quality.json').read_text(encoding='utf8'))
    if (meta.get('schema_version') != 2 or meta.get('training_candidate') is not True
            or meta.get('joint_sample_source') != 'encoder'
            or quality['valid'] is not True):
        raise ValueError('需要通过质量检查的 v2 编码器数据')
    snapshot = (root / 'config.json').read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != meta['config_sha256']:
        raise ValueError('配置快照哈希不匹配')
    config = json.loads(snapshot)
    names = episode_cameras(meta, config)
    joint_ts, joints = load_joint_table(root)
    commands, targets = load_commands(root, joint_ts)
    cameras = {name: load_frame_timestamps(root / f'{name}_frames.csv', strict=True)
               for name in names}
    if len(joints) != meta['num_frames'] or any(
            len(times) != meta['frame_counts'][name] for name, times in cameras.items()):
        raise ValueError('采样数量与元数据不一致')
    telemetry = load_telemetry(root, meta, joint_names(config), joint_ts, quality)
    return TrainingData(meta, quality, config, joint_ts, joints, commands, targets, cameras, telemetry)


def training_rows(ep_dir, fps=None):
    """Resample v2 observations and select an absolute command one step ahead."""
    yield from load_training_data(ep_dir).rows(fps)
