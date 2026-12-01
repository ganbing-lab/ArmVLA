"""采集端和转换端共用的时间戳读取与最近邻匹配。"""

import bisect
import csv
import math
import os
from itertools import chain
from typing import List, Optional, Sequence, Tuple

DEFAULT_TOLERANCE = 0.05  # 秒，约 1.5 个 30Hz 帧周期


def load_frame_timestamps(path: str) -> List[float]:
    """读取 *_frames.csv，返回按帧顺序的相对时间戳（秒）

    兼容只有一列时间戳的文件。
    """
    timestamps: List[float] = []
    with open(path, 'r', encoding='utf-8-sig', newline='') as f:
        reader = (row for row in csv.reader(f) if row)
        first = next(reader, None)
        if first is None:
            return timestamps
        columns = len(first)
        header = [value.strip() for value in first]
        rows = reader
        if header not in (['timestamp'], ['frame_index', 'timestamp']):
            rows = chain((first,), reader)
        for index, row in enumerate(rows):
            if len(row) != columns or columns not in (1, 2):
                raise ValueError(f'{path}: 第 {index + 1} 条帧记录列数错误')
            if columns == 2:
                try:
                    frame_index = int(row[0])
                except ValueError as error:
                    raise ValueError(f'{path}: 非法帧序号 {row[0]!r}') from error
                if frame_index != index:
                    raise ValueError(f'{path}: 预期帧序号 {index}，实际为 {frame_index}')
            timestamps.append(float(row[-1]))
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


def _ensure_sorted(values: Sequence[float], path: str) -> None:
    """最近邻匹配依赖有限且升序的时间戳。"""
    prev = -math.inf
    for cur in values:
        if not math.isfinite(cur):
            raise ValueError(f'{path}: 时间戳必须为有限数（{cur}）')
        if cur < prev:
            raise ValueError(f'{path}: 时间戳不是升序（{prev} -> {cur}）')
        prev = cur


def nearest_index(query: float, ref: Sequence[float]) -> int:
    """ref 中距离 query 最近的索引（ref 必须升序且非空）"""
    if not ref or not math.isfinite(query):
        raise ValueError('最近邻匹配需要有限的查询时间戳和非空参照序列')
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

    tolerance=None 表示不限容差；非有限或超出容差的 query 返回 None。
    ref_ts 为空时全部返回 None（调用方应据此丢弃整个 episode）。
    """
    if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError('匹配容差必须为有限非负数或 None')
    if not ref_ts:
        return [None] * len(query_ts)
    _ensure_sorted(ref_ts, '参照时间戳')

    result: List[Optional[int]] = []
    for ts in query_ts:
        if not math.isfinite(ts):
            result.append(None)
            continue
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
