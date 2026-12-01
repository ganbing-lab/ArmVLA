"""
视频帧 ↔ 关节数据 时间戳对齐

采集端现在会为每个 episode 落盘三份时间序列：
    joints.csv              timestamp, j1..j6, gripper        （执行臂实际角度）
    chest_frames.csv        frame_index, timestamp            （胸口视频逐帧时间戳）
    wrist_frames.csv        frame_index, timestamp            （腕部视频逐帧时间戳）

三者时间戳都以 episode 起始时刻为零点（time.monotonic 差值）。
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

from collect.timestamps import (
    DEFAULT_TOLERANCE,
    coverage,
    load_frame_timestamps,
    load_joint_table,
    nearest_index,
    nearest_indices,
)

__all__ = [
    'DEFAULT_TOLERANCE',
    'coverage',
    'load_frame_timestamps',
    'load_joint_table',
    'nearest_index',
    'nearest_indices',
]
