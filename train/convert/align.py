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

import bisect
import csv
import os
from typing import List, Optional, Sequence, Tuple

DEFAULT_TOLERANCE = 0.05  # 秒，约 1.5 个 30Hz 帧周期


def load_frame_timestamps(path: str) -> List[float]:
    """读取 *_frames.csv，返回按帧顺序的相对时间戳（秒）

    兼容只有一列时间戳的文件。
    """
    timestamps: List[float] = []
    with open(path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return timestamps
        has_header = not _is_float(header[0])
        if not has_header:
            timestamps.append(float(header[1] if len(header) > 1 else header[0]))
        for row in reader:
            if not row:
                continue
            value = row[1] if len(row) > 1 else row[0]
            timestamps.append(float(value))
    _ensure_sorted(timestamps, path)
    return timestamps


def load_joint_table(ep_dir: str) -> Tuple[List[float], List[List[float]]]:
    """读取 joints.csv，返回 (时间戳列表, 关节列表)"""
    path = os.path.join(ep_dir, 'joints.csv')
    timestamps: List[float] = []
    joints: List[List[float]] = []
    with open(path, 'r', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row:
                continue
            timestamps.append(float(row[0]))
            joints.append([float(v) for v in row[1:]])
    _ensure_sorted(timestamps, path)
    return timestamps, joints


def _ensure_sorted(values: List[float], path: str) -> None:
    """最近邻匹配依赖升序时间戳；乱序数据必须尽早报错而不是静默错位"""
    for prev, cur in zip(values, values[1:]):
        if cur < prev:
            raise ValueError(f'{path}: 时间戳不是升序（{prev} -> {cur}）')


def nearest_index(query: float, ref: Sequence[float]) -> int:
    """ref 中距离 query 最近的索引（ref 必须升序且非空）"""
    pos = bisect.bisect_left(ref, query)
    if pos == 0:
        return 0
    if pos >= len(ref):
        return len(ref) - 1
    before, after = ref[pos - 1], ref[pos]
    return pos - 1 if (query - before) <= (after - query) else pos


def nearest_indices(
    query_ts: Sequence[float],
    ref_ts: Sequence[float],
    tolerance: Optional[float] = DEFAULT_TOLERANCE,
) -> List[Optional[int]]:
    """把 query 时间戳逐个匹配到 ref 上，返回索引列表

    tolerance=None 表示不限容差；超出容差的 query 返回 None。
    ref_ts 为空时全部返回 None（调用方应据此丢弃整个 episode）。
    """
    if not ref_ts:
        return [None] * len(query_ts)

    result: List[Optional[int]] = []
    for ts in query_ts:
        idx = nearest_index(ts, ref_ts)
        if tolerance is not None and abs(ref_ts[idx] - ts) > tolerance:
            result.append(None)
        else:
            result.append(idx)
    return result


def coverage(
    query_ts: Sequence[float],
    ref_ts: Sequence[float],
    tolerance: Optional[float] = DEFAULT_TOLERANCE,
) -> Tuple[int, int, float]:
    """返回 (匹配上的数量, 总数, 匹配率)，用于导入时做数据质量检查"""
    matches = nearest_indices(query_ts, ref_ts, tolerance)
    hit = sum(1 for m in matches if m is not None)
    total = len(matches)
    return hit, total, (hit / total if total else 0.0)


def _is_float(text: str) -> bool:
    try:
        float(text)
        return True
    except (TypeError, ValueError):
        return False
