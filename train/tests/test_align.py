"""时间戳最近邻匹配测试"""

import csv
import os
import shutil
import unittest
import uuid

from train.convert.align import (
    coverage,
    load_frame_timestamps,
    load_joint_table,
    nearest_index,
    nearest_indices,
)


def make_temp_dir(prefix: str) -> str:
    """工作区根目录下的临时目录（避开 Windows 上 0o700 目录的受限 DACL）"""
    path = os.path.join(os.getcwd(), f'{prefix}{uuid.uuid4().hex[:8]}')
    os.makedirs(path)
    return path


class TestNearestIndex(unittest.TestCase):
    def test_exact_and_between(self):
        ref = [0.0, 0.1, 0.2, 0.3]
        self.assertEqual(nearest_index(0.1, ref), 1)
        self.assertEqual(nearest_index(0.14, ref), 1)   # 距 0.1 更近
        self.assertEqual(nearest_index(0.16, ref), 2)
        self.assertEqual(nearest_index(-1.0, ref), 0)
        self.assertEqual(nearest_index(9.0, ref), 3)


class TestNearestIndices(unittest.TestCase):
    def setUp(self):
        self.ref = [0.0, 0.033, 0.066, 0.100]

    def test_all_within_tolerance(self):
        query = [0.001, 0.034, 0.067]
        self.assertEqual(nearest_indices(query, self.ref, tolerance=0.02), [0, 1, 2])

    def test_out_of_tolerance_returns_none(self):
        query = [0.5]
        self.assertEqual(nearest_indices(query, self.ref, tolerance=0.02), [None])

    def test_no_tolerance_always_matches(self):
        self.assertEqual(nearest_indices([0.5], self.ref, tolerance=None), [3])

    def test_empty_reference(self):
        self.assertEqual(nearest_indices([0.0, 0.1], []), [None, None])

    def test_coverage(self):
        hit, total, ratio = coverage([0.0, 0.033, 0.9], self.ref, tolerance=0.02)
        self.assertEqual((hit, total), (2, 3))
        self.assertAlmostEqual(ratio, 2 / 3)

    def test_nonfinite_values_do_not_match(self):
        self.assertEqual(nearest_indices([float('nan'), float('inf')], self.ref), [None, None])
        with self.assertRaises(ValueError):
            nearest_indices([0.1], [float('nan')])

    def test_coverage_empty(self):
        self.assertEqual(coverage([], self.ref), (0, 0, 0.0))


class TestLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = make_temp_dir('_armtest_align_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_frame_timestamps_with_header(self):
        path = os.path.join(self.tmp, 'chest_frames.csv')
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['frame_index', 'timestamp'])
            for i, ts in enumerate([0.0, 0.033, 0.067]):
                w.writerow([i, f'{ts:.6f}'])
        self.assertEqual(load_frame_timestamps(path), [0.0, 0.033, 0.067])

    def test_frame_timestamps_without_header(self):
        path = os.path.join(self.tmp, 'wrist_frames.csv')
        with open(path, 'w', newline='', encoding='utf-8') as f:
            f.write('0,0.000000\n1,0.040000\n')
        self.assertEqual(load_frame_timestamps(path), [0.0, 0.04])

    def test_rejects_invalid_frame_indices_and_timestamps(self):
        path = os.path.join(self.tmp, 'bad_frames.csv')
        for rows in ('0,0.0\n2,0.5\n', '0,0.0\n0,0.5\n', '1,0.0\n', '0,nan\n', '0,inf\n', '0.1\n'):
            with self.subTest(rows=rows):
                with open(path, 'w', newline='', encoding='utf-8') as f:
                    f.write('frame_index,timestamp\n' + rows)
                with self.assertRaises(ValueError):
                    load_frame_timestamps(path)

    def test_supports_legacy_single_timestamp_column(self):
        path = os.path.join(self.tmp, 'single_column.csv')
        with open(path, 'w', newline='', encoding='utf-8') as f:
            f.write('timestamp\n0.0\n0.03\n')
        self.assertEqual(load_frame_timestamps(path), [0.0, 0.03])

    def test_load_joint_table(self):
        ep = os.path.join(self.tmp, 'episode_20261128_001')
        os.makedirs(ep)
        with open(os.path.join(ep, 'joints.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['timestamp', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'gripper'])
            w.writerow(['0.0000'] + ['0.1'] * 7)
            w.writerow(['0.0333'] + ['0.2'] * 7)
        ts, joints = load_joint_table(ep)
        self.assertEqual(ts, [0.0, 0.0333])
        self.assertEqual(len(joints), 2)
        self.assertEqual(joints[1], [0.2] * 7)

    def test_unsorted_timestamps_rejected(self):
        ep = os.path.join(self.tmp, 'episode_bad')
        os.makedirs(ep)
        with open(os.path.join(ep, 'joints.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['timestamp'] + [f'j{i}' for i in range(1, 7)] + ['gripper'])
            w.writerow(['0.10'] + ['0'] * 7)
            w.writerow(['0.05'] + ['0'] * 7)
        with self.assertRaises(ValueError):
            load_joint_table(ep)

        path = os.path.join(self.tmp, 'bad_frames.csv')
        with open(path, 'w', newline='', encoding='utf-8') as f:
            f.write('frame_index,timestamp\n0,0.1\n1,0.0\n')
        with self.assertRaises(ValueError):
            load_frame_timestamps(path)


if __name__ == '__main__':
    unittest.main()
