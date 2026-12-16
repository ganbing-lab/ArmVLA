"""
视频帧 ↔ 关节数据 时间戳对齐

采集端现在会为每个 episode 落盘以下时间序列：
    joints.csv              timestamp, j1..j6, gripper        （执行臂实际角度）
    motion.csv              控制周期的指令和操控臂采样（v2）
    chest_frames.csv        frame_index, timestamp            （胸口视频逐帧时间戳）
    wrist_frames.csv        frame_index, timestamp            （腕部视频逐帧时间戳）

各路时间戳都以 episode 起始时刻为零点（time.monotonic 差值）。
本模块按“最近邻 + 容差”把视频帧匹配到关节样本，替代按帧号硬对齐。

典型用法（后续 to_lerobot.py 里）：
    joint_ts, joints = load_joint_table(ep_dir)
    cam_ts = load_frame_timestamps(ep_dir / 'chest_frames.csv')
    idx = nearest_indices(cam_ts, joint_ts, tolerance=1.5 / fps)
    for fi, ji in enumerate(idx):
        if ji is None:
            continue          # 该帧没有足够近的关节样本，丢弃或插值
        state = joints[ji]
        image = read_video_frame(ep_dir / 'chest.mp4', fi)
"""

import hashlib
import json
from pathlib import Path

from collect.timestamps import (
    load_commands,
    DEFAULT_TOLERANCE,
    coverage,
    load_frame_timestamps,
    load_joint_table,
    nearest_index,
    nearest_indices,
)

__all__ = [
    'training_rows',
    'DEFAULT_TOLERANCE',
    'coverage',
    'load_frame_timestamps',
    'load_joint_table',
    'nearest_index',
    'nearest_indices',
]


def training_rows(ep_dir, fps=30):
    """Resample v2 observations and select an absolute command one step ahead."""
    root = Path(ep_dir)
    meta = json.loads((root / 'meta.json').read_text(encoding='utf8'))
    if (meta.get('schema_version') != 2 or not meta.get('training_candidate')
            or meta.get('joint_sample_source') != 'encoder'
            or not json.loads((root / 'quality.json').read_text(encoding='utf8'))['valid']):
        raise ValueError('需要通过质量检查的 v2 编码器数据')
    if hashlib.sha256((root / 'config.json').read_bytes()).hexdigest() != meta['config_sha256']:
        raise ValueError('配置快照哈希不匹配')
    joint_ts, joints = load_joint_table(root)
    commands, targets = load_commands(root, joint_ts)
    cameras = {name: load_frame_timestamps(root / f'{name}_frames.csv')
               for name in ('chest', 'wrist')}
    if len(joints) != meta['num_frames'] or any(
            len(times) != meta['frame_counts'][name] for name, times in cameras.items()):
        raise ValueError('采样数量与元数据不一致')
    start = max(joint_ts[0], *(t[0] for t in cameras.values()))
    end = min(commands[-1] - 1 / fps, *(t[-1] for t in cameras.values()))
    for i in range(int((end - start) * fps) + 1):
        t = start + i / fps
        if t > end:
            break
        state = nearest_index(t, joint_ts)
        action = nearest_index(t + 1 / fps, commands)
        frames = {name: nearest_index(t, times) for name, times in cameras.items()}
        if (commands[action] <= joint_ts[state]
                or abs(commands[action] - t - 1 / fps) > 0.5 / fps
                or abs(joint_ts[state] - t) > 0.5 / fps
                or any(abs(cameras[k][v] - t) > 0.5 / fps for k, v in frames.items())):
            continue
        yield dict(timestamp=t, state=joints[state], action=targets[action],
                   action_timestamp=commands[action], state_timestamp=joint_ts[state],
                   frames=frames)
