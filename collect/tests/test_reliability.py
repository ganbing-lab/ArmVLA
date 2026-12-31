import csv
import errno
import json
import shutil
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from collect.config import load_config
from collect.core.camera import CameraConfig, DualCamera, Frame, cameras_from_config
from collect.core.mirror import MirrorController
from collect.core.recorder import EpisodeRecorder
from collect.core.servo import ArmServos, ServoCalibration
from collect.services.session import Cycle, JointTelemetry, release_devices
from collect.services.validation import inspect_streams
from collect.tests.test_mirror import FakeArm
from collect.tests.test_recorder import FakeCameras, make_temp_dir
from collect.tests.test_servo import feedback_response, make_bus
from collect.timestamps import DEFAULT_NAMES, load_joint_table, load_commands


TELEMETRY = tuple(JointTelemetry(i, i * 6.5, -i / 10) for i in range(1, 8))


class TestReliability(unittest.TestCase):
    def setUp(self):
        self.root = Path(make_temp_dir('_quality_'))
        self.addCleanup(shutil.rmtree, self.root)
        ids = list(range(1, 8))
        self.mirror = MirrorController(FakeArm(ids), FakeArm(ids), {i: i for i in ids})

    def test_consecutive_misses_latch_fault(self):
        event = threading.Event()
        self.mirror.on_error = lambda exc: event.set()
        self.mirror.controller_arm.fail = True
        self.mirror.start()
        self.addCleanup(self.mirror.stop)
        self.assertTrue(event.wait(2))
        self.mirror.controller_arm.fail = False
        with self.assertRaises(RuntimeError):
            self.mirror.start()
        self.assertFalse(self.mirror.executor_arm.written)

    def test_timeout_retains_thread_and_bus(self):
        worker = self.mirror._thread = Mock()
        worker.is_alive.return_value = True
        bus = Mock()
        with self.assertRaises(TimeoutError):
            release_devices(self.mirror, None, None, bus)
        self.assertIs(self.mirror._thread, worker)
        bus.close.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.mirror.start()

    def test_joint_csv_rejects_bad_header_columns_range_and_jump(self):
        header = ['timestamp', *DEFAULT_NAMES]
        for rows in [
            [['time', *DEFAULT_NAMES], [0] * 8],
            [header, [0, 'nan', 2]], [header, [0, 'nan', *([0] * 6)]],
            [header, [0, 'inf', *([0] * 6)]], [header, [0] + [10] * 7],
            [header, [0] * 8, [0.02] + [1] * 7],
            [header, [0] * 8, [0] * 8],
        ]:
            with self.subTest(rows=rows):
                with (self.root / 'joints.csv').open('w', newline='') as dest:
                    csv.writer(dest).writerows(rows)
                with self.assertRaises(ValueError):
                    load_joint_table(self.root)

    def test_interruption_and_slow_video(self):
        full = [i / 30 for i in range(300)]
        for times in (full[:1], full[::2], full[:90] + full[103:], full[:-30]):
            report = inspect_streams(full, {'chest': full, 'wrist': times}, 10, 30, {})
            self.assertTrue(report['errors'])
        self.assertTrue(inspect_streams(full[:70] + full[90:], {'chest': full}, 10, 30, {})['errors'])

    def record(self, wrist_count, fps=30):
        config = load_config()
        config['cameras'] = {name: dict(device_id=i, fps=30, width=64, height=48)
                             for i, name in enumerate(('chest', 'wrist'))}
        config['controller_servos']['ids'] = self.mirror.controller_arm.ids
        config['executor_servos']['joint_names'][0] = 'base'
        config['recording']['fps'] = fps
        rec = EpisodeRecorder(self.mirror, FakeCameras(300, wrist_count), self.root, fps=fps, config=config)
        with patch('collect.core.recorder.time', wraps=time) as clock:
            clock.perf_counter.return_value = 100
            rec.start()
            for i in range(500):
                t = 100 + i / 50
                self.mirror.samples.publish(Cycle(t + .002, (0,) * 7, t + .001,
                                                  (.1,) * 7, t, (.2,) * 7, TELEMETRY))
            clock.perf_counter.return_value = 110
            rec.stop()
        return Path(rec.last_episode_dir)

    def test_serial_feedback_reaches_csv_and_missing_gripper_skips_whole_cycle(self):
        ids = self.mirror.executor_arm.ids
        bus = make_bus()
        cal = ServoCalibration(load_config()['servo_calibration'])
        self.mirror.executor_arm = ArmServos(bus, ids, cal)
        rec = EpisodeRecorder(self.mirror, FakeCameras(2, 2), self.root)
        with patch('collect.core.recorder.time', wraps=time) as clock, patch(
                'collect.core.mirror.sample_clock') as sample_clock:
            clock.perf_counter.return_value = 100
            rec.start()
            try:
                for i in range(3):
                    sample_clock.return_value = 100 + i * 0.02
                    bus.ser._responses.append(b''.join(
                        feedback_response(sid, 2047, 100, 0x400 | sid, i + sid)
                        for sid in ids if not (sid == 7 and i == 1)))
                    self.assertEqual(self.mirror._tick(), i != 1)
            finally:
                clock.perf_counter.return_value = 100.05
                rec.stop()
        ep = Path(rec.last_episode_dir)
        with (ep / 'telemetry.csv').open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual([float(r['timestamp']) for r in rows], load_joint_table(ep)[0])
        self.assertEqual([float(r['gripper_current_ma']) for r in rows], [45.5, 58.5])
        self.assertLess(float(rows[0]['j2_velocity_rad_s']), 0)
        self.assertEqual(float(rows[0]['gripper_load_pct']), -0.7)

    def test_incomplete_or_nonfinite_telemetry_never_published(self):
        for values in (None, TELEMETRY[:-1], (JointTelemetry(0, float('nan'), 0),) * 7):
            with self.subTest(values=values):
                rec = EpisodeRecorder(self.mirror, FakeCameras(), self.root)
                rec.start()
                t = time.perf_counter()
                self.mirror.samples.publish(Cycle(t, (0,)*7, t, (0,)*7, t, (0,)*7, values))
                with self.assertRaisesRegex(RuntimeError, '遥测'):
                    rec.stop()
                self.assertTrue(rec._telemetry.closed)
                self.assertFalse((Path(rec.last_episode_dir) / 'meta.json').exists())

    def test_misaligned_telemetry_never_published(self):
        original = EpisodeRecorder._close_tables

        def corrupt_timestamp(rec):
            original(rec)
            path = Path(rec.last_episode_dir) / 'telemetry.csv'
            header, first, rest = path.read_text().split('\n', 2)
            path.write_text(header + '\n999,' + first.split(',', 1)[1] + '\n' + rest)

        with patch.object(EpisodeRecorder, '_close_tables', corrupt_timestamp):
            with self.assertRaisesRegex(ValueError, '关节时间戳不一致'):
                self.record(300)
        self.assertFalse((next(self.root.iterdir()) / 'meta.json').exists())

    def test_adjacent_ticks_can_share_a_clock_reading(self):
        ep = self.record(300)
        times, _ = load_joint_table(ep)
        with (ep / 'motion.csv').open() as source:
            rows = list(csv.reader(source))
        rows[2][9] = rows[1][0]
        with (ep / 'motion.csv').open('w', newline='') as dest:
            csv.writer(dest).writerows(rows)
        self.assertEqual(len(load_commands(ep, times)[0]), 500)

    def test_freeze_video_before_join_and_keep_timed_out_writer(self):
        effects = Mock()
        rec = EpisodeRecorder(self.mirror, effects.camera, self.root)
        rec._thread = effects.worker
        rec._episode_dir = self.root
        effects.worker.is_alive.return_value = True
        effects.camera.stop_recording.side_effect = OSError('video failure')
        with self.assertRaises(OSError):
            rec.stop()
        self.assertTrue(rec.pending_shutdown)
        self.assertIs(rec._thread, effects.worker)
        self.assertEqual([call[0] for call in effects.mock_calls][:2],
                         ['camera.pause_recording', 'worker.join'])

    def test_full_rate_queue_and_config(self):
        ep = self.record(300)
        meta = json.loads((ep / 'meta.json').read_text(encoding='utf8'))
        self.assertTrue(meta['training_candidate'])
        self.assertEqual(len(meta['config_sha256']), 64)
        self.assertEqual(meta['telemetry_file'], 'telemetry.csv')
        times, _ = load_joint_table(ep)
        self.assertEqual(len(times), 500)
        with (ep / 'telemetry.csv').open() as source:
            telemetry = list(csv.DictReader(source))
        self.assertEqual([float(r['timestamp']) for r in telemetry], times)
        self.assertEqual(len(telemetry[0]), 22)
        self.assertEqual(float(telemetry[0]['base_velocity_rad_s']), 1)
        self.assertEqual(float(telemetry[0]['j2_current_ma']), 13)
        self.assertEqual(float(telemetry[-1]['gripper_load_pct']), -0.7)
        from collect.ui.dataset_viewer import load_curves
        curves = load_curves(ep, meta)
        self.assertEqual(curves['负载 (%)']['gripper'][-1], -0.7)
        self.assertEqual(curves['角速度 (rad/s)']['base'][0], 1)
        self.assertEqual(curves['电流 (mA)']['j2'][0], 13)
        self.assertTrue(all(curve['timestamp'] == times for curve in curves.values()))
        with (ep / 'motion.csv').open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 500)
        from train.convert.align import training_rows
        samples = list(training_rows(ep))
        self.assertGreater(len(samples), 290)
        self.assertTrue(all(r['action_timestamp'] > r['state_timestamp'] for r in samples))
        self.assertEqual(samples[0]['action'], [.1] * 7)
        self.assertEqual(samples[0]['state'], [0] * 7)
        (ep / 'config.json').write_text('{}')
        with self.assertRaises(ValueError):
            list(training_rows(ep))
        self.assertEqual(float(rows[-1]['command_base']), .1)
        self.assertEqual(float(rows[-1]['controller_1']), .2)

    def test_single_wrist_frame_never_published(self):
        with self.assertRaisesRegex(RuntimeError, 'wrist'):
            self.record(1)
        ep = next(self.root.iterdir())
        self.assertFalse((ep / 'meta.json').exists())
        self.assertTrue((ep / 'motion.csv').exists())
        self.assertFalse(json.loads((ep / 'quality.json').read_text(encoding='utf8'))['valid'])

    def test_writer_start_and_pause_failure_keep_resources_until_retry(self):
        cameras = FakeCameras()
        cameras.pause_recording = Mock(side_effect=[OSError('pause failure'), None])
        rec = EpisodeRecorder(self.mirror, cameras, self.root)
        with patch('collect.core.recorder.threading') as threads:
            threads.Thread.return_value.start.side_effect = RuntimeError('cannot start')
            with self.assertRaisesRegex(OSError, 'pause failure'):
                rec.start()
        self.assertTrue(rec.pending_shutdown)
        report_path = Path(rec.last_episode_dir) / 'quality.json'
        report = json.loads(report_path.read_text(encoding='utf8'))
        self.assertIn('cannot start', report['reason'])
        self.assertIn('pause failure', report['secondary_errors'])
        with self.assertRaises(RuntimeError):
            rec.start()
        with self.assertRaisesRegex(RuntimeError, 'cannot start'):
            rec.stop()
        self.assertFalse(rec.pending_shutdown)
        self.assertEqual(report, json.loads(report_path.read_text(encoding='utf8')))
        self.assertTrue(rec._csv_file.closed and rec._motion.closed)
        self.assertTrue(cameras.chest.stopped and cameras.wrist.stopped)
        self.assertFalse((Path(rec.last_episode_dir) / 'meta.json').exists())

    def test_transport_exception_locks_even_if_next_cycle_would_succeed(self):
        self.mirror.controller_arm.read_positions_enc = Mock(side_effect=OSError('lost'))
        event = threading.Event()
        self.mirror.on_error = lambda exc: event.set()
        self.mirror.start()
        self.addCleanup(self.mirror.stop)
        self.assertTrue(event.wait(2))
        self.mirror.controller_arm.read_positions_enc.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.mirror.resume()
        with self.assertRaises(RuntimeError):
            self.mirror.start()

    def test_full_queue_rejects_without_overwriting(self):
        queue = self.mirror.samples.attach()
        for i in range(4096):
            self.mirror.samples.publish(i)
        with self.assertRaisesRegex(RuntimeError, '队列已满'):
            self.mirror.samples.publish(4096)
        self.assertEqual(queue.get_nowait(), 0)

    def test_valid_short_capture_with_no_future_target_is_not_a_candidate(self):
        cameras = FakeCameras(2, 2)
        rec = EpisodeRecorder(self.mirror, cameras, self.root, config={'recording': {}})
        with patch('collect.core.recorder.time', wraps=time) as clock:
            clock.perf_counter.return_value = 100
            rec.start()
            ep = Path(rec.last_episode_dir)
            for name in ('chest', 'wrist'):
                (ep / f'{name}_frames.csv').write_text('frame_index,timestamp\n0,0.03\n1,0.07\n')
            for t in (100.02, 100.06):
                self.mirror.samples.publish(Cycle(t, (0,)*7, t-.001, (.1,)*7, t-.002, (.2,)*7, TELEMETRY))
            clock.perf_counter.return_value = 100.074
            rec.stop()
        self.assertEqual(json.loads((ep / 'quality.json').read_text(encoding='utf8'))['training_rows'], 0)
        self.assertFalse(json.loads((ep / 'meta.json').read_text(encoding='utf8'))['training_candidate'])

    def test_configured_capture_files_metadata_quality_and_alignment(self):
        from train.convert.align import training_rows

        for views in (['top'], ['front', 'left', 'tool']):
            cfg = load_config()
            cfg['controller_servos']['ids'] = self.mirror.controller_arm.ids
            cfg['cameras'] = {name: dict(device_id=i, fps=30-i*5, width=64+i*8, height=48)
                              for i, name in enumerate(views)}
            cameras = cameras_from_config(cfg['cameras'])
            rec = EpisodeRecorder(self.mirror, cameras, self.root, config=cfg)
            with self.subTest(views=views), patch('collect.core.recorder.time', wraps=time) as clock:
                clock.perf_counter.return_value = 100
                rec.start('移动工具')
                try:
                    for i in range(50):
                        t = 100 + i / 50
                        self.mirror.samples.publish(Cycle(t+.002, (0,)*7, t+.001, (.1,)*7, t, (.2,)*7, TELEMETRY))
                    for camera in cameras.devices.values():
                        spec = camera.cfg
                        for i in range(spec.fps):
                            img = np.full((spec.height, spec.width, 3), i * 5, dtype=np.uint8)
                            with camera._write_lock:
                                camera._write_frame(Frame(img, 100 + i / spec.fps))
                finally:
                    clock.perf_counter.return_value = 101
                    rec.stop()
                root = Path(rec.last_episode_dir)
                meta = json.loads((root / 'meta.json').read_text(encoding='utf8'))
                quality = json.loads((root / 'quality.json').read_text(encoding='utf8'))
                self.assertTrue(meta['training_candidate'])
                self.assertEqual(meta['cameras'], views)
                self.assertEqual({p.stem for p in root.glob('*.mp4')}, set(views))
                self.assertEqual(set(quality['streams']), {'joints', *views})
                for name in views:
                    self.assertEqual(meta['frame_counts'][name], cfg['cameras'][name]['fps'])
                    self.assertEqual(meta['timestamp_files'][name], name + '_frames.csv')
                rows = list(training_rows(root, 20))
                self.assertGreater(len(rows), 15)
                self.assertEqual(list(rows[0]['frames']), views)
                if len(views) == 3:
                    self.assertNotEqual(rows[-1]['frames']['front'], rows[-1]['frames']['tool'])

    def test_10s_real_mp4_and_changing_commands(self):
        from train.convert.align import training_rows
        cfg = load_config()
        cfg['controller_servos']['ids'] = self.mirror.controller_arm.ids
        cfg['cameras'] = {name: dict(device_id=i, fps=30, width=64, height=48)
                          for i, name in enumerate(('chest', 'wrist'))}
        cameras = DualCamera(*(CameraConfig(name=name, **cfg['cameras'][name])
                               for name in ('chest', 'wrist')))
        rec = EpisodeRecorder(self.mirror, cameras, self.root, config=cfg)
        with patch('collect.core.recorder.time', wraps=time) as clock:
            clock.perf_counter.return_value = 100
            rec.start()
            try:
                for i in range(500):
                    t = 100 + i / 50
                    self.mirror.samples.publish(Cycle(t+.002, (i/2000,)*7, t+.001,
                                                      (i/1000,)*7, t, (i/1000,)*7, TELEMETRY))
                for i in range(300):
                    frame = Frame(np.full((48, 64, 3), i % 256, dtype=np.uint8), 100+i/30)
                    for camera in (cameras.chest, cameras.wrist):
                        with camera._write_lock:
                            camera._write_frame(frame)
            finally:
                clock.perf_counter.return_value = 110
                rec.stop()
        ep = Path(rec.last_episode_dir)
        self.assertEqual(len(list(ep.iterdir())), 10)
        quality = json.loads((ep / 'quality.json').read_text(encoding='utf8'))
        self.assertEqual(quality['streams']['joints']['count'], 500)
        for name in ('chest', 'wrist'):
            self.assertEqual(quality['streams'][name]['count'], 300)
        rows = list(training_rows(ep))
        self.assertEqual(len(rows), quality['training_rows'])
        self.assertGreater(len(rows), 290)
        for row in rows:
            i = round((row['timestamp'] + 1/30 - .001) * 50)
            j = round((row['timestamp'] - .002) * 50)
            self.assertEqual(row['action'], [i/1000]*7)
            self.assertEqual(row['state'], [j/2000]*7)
            self.assertAlmostEqual(row['action_timestamp'], i/50 + .001)

    def test_motion_target_range_and_jump_rejected(self):
        ep = self.record(300)
        times, _ = load_joint_table(ep)
        with (ep / 'motion.csv').open() as source:
            rows = list(csv.reader(source))
        for column, value in ((2, 10), (4, 1.1), (8, -0.1)):
            with self.subTest(column=column):
                rows[2][column] = value
                with (ep / 'motion.csv').open('w', newline='') as dest:
                    csv.writer(dest).writerows(rows)
                with self.assertRaises(ValueError):
                    load_commands(ep, times)
                rows[2][column] = .1

    def test_report_failure_does_not_mask_first_error(self):
        rec = EpisodeRecorder(self.mirror, FakeCameras(), self.root)
        rec.start()
        rec.invalid_reason = 'lost connection'
        with patch('collect.core.recorder.save_json', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(RuntimeError, 'lost connection') as caught:
                rec.stop()
        self.assertIn('disk full', ' '.join(caught.exception.__notes__))
        self.assertFalse((Path(rec.last_episode_dir) / 'meta.json').exists())

    def test_training_grid_defaults_to_accepted_rate(self):
        from train.convert.align import training_rows
        ep = self.record(300, fps=25)
        rows = list(training_rows(ep))
        report = json.loads((ep / 'quality.json').read_text(encoding='utf8'))
        self.assertEqual(report['training_rows'], len(rows))
        self.assertAlmostEqual(rows[1]['timestamp'] - rows[0]['timestamp'], .04)
        self.assertGreater(len(list(training_rows(ep, fps=30))), len(rows))
        with self.assertRaisesRegex(ValueError, '没有可用'):
            list(training_rows(ep, fps=.05))

    def test_double_video_timeout_records_both_and_keeps_writers_for_retry(self):
        cameras = DualCamera(*(CameraConfig(name, i, 64, 48, 30)
                               for i, name in enumerate(('chest', 'wrist'))))
        rec = EpisodeRecorder(self.mirror, cameras, self.root)
        with patch('collect.core.camera.cv2.VideoWriter', side_effect=[Mock(), Mock()]):
            rec.start()
        cameras.chest.WRITE_WAIT = cameras.wrist.WRITE_WAIT = .01
        with cameras.chest._write_lock, cameras.wrist._write_lock:
            with self.assertRaisesRegex(TimeoutError, 'chest'):
                rec.stop()
        self.assertTrue(rec.pending_shutdown)
        self.assertIsNotNone(cameras.chest._writer)
        self.assertIsNotNone(cameras.wrist._writer)
        path = Path(rec.last_episode_dir) / 'quality.json'
        report = json.loads(path.read_text(encoding='utf8'))
        self.assertIn('chest', report['reason'])
        self.assertIn('wrist', report['secondary_errors'][0])
        with self.assertRaises(RuntimeError):
            rec.stop()
        self.assertFalse(rec.pending_shutdown or cameras.pending_writes)
        self.assertEqual(json.loads(path.read_text(encoding='utf8'))['reason'], report['reason'])

    def test_identical_disk_errors_keep_camera_and_operation(self):
        cameras = DualCamera(*(CameraConfig(name, i, 64, 48, 30)
                               for i, name in enumerate(('chest', 'wrist'))))
        rec = EpisodeRecorder(self.mirror, cameras, self.root)
        with patch('collect.core.camera.cv2.VideoWriter', side_effect=[Mock(), Mock()]):
            rec.start()
        for camera in (cameras.chest, cameras.wrist):
            camera._ts_file.close()
            camera._ts_file = Mock(closed=False)
            camera._ts_file.close.side_effect = [OSError(errno.ENOSPC, 'disk full'), None]
        with self.assertRaisesRegex(RuntimeError, 'chest.*时间戳.*disk full'):
            rec.stop()
        self.assertTrue(rec.pending_shutdown)
        path = Path(rec.last_episode_dir) / 'quality.json'
        report = json.loads(path.read_text(encoding='utf8'))
        self.assertRegex(report['reason'], 'chest.*时间戳.*disk full')
        self.assertRegex(report['secondary_errors'][0], 'wrist.*时间戳.*disk full')
        with self.assertRaisesRegex(RuntimeError, 'chest'):
            rec.stop()
        self.assertFalse(rec.pending_shutdown or cameras.pending_writes)
        self.assertFalse(path.with_name('meta.json').exists())
