"""Small on-disk RAW v2 fixtures with distinct encoder, command and controller values."""

import csv
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

from collect.timestamps import DEFAULT_NAMES
from train.convert.publish import publish

HAS_DATASET = find_spec("lerobot") is not None
if HAS_DATASET:
    import av
    import cv2
    import numpy as np
    from lerobot.datasets import LeRobotDataset

    from train.convert.raw import image_key, read_json
    from train.convert.to_lerobot import convert, REPO
    from train.convert.validate import validate


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        csv.writer(out).writerows(rows)


def fixture(raw, name="episode_001", language="夹起螺丝刀", missing=(), offset=0, views=("chest", "wrist")):
    path = raw / name
    path.mkdir(parents=True)
    cameras = {c: dict(width=64, height=48, fps=20) for c in views}
    save(path / "config.json", dict(recording=dict(read_executor_feedback=True), cameras=cameras,
                                    controller_servos=dict(ids=[11, 17]),
                                    executor_servos=dict(joint_names=DEFAULT_NAMES)))
    joints = [["timestamp", *DEFAULT_NAMES]]
    motion = [["timestamp", "command_timestamp", *["command_" + n for n in DEFAULT_NAMES],
               "controller_timestamp", "controller_11", "controller_17"]]
    for i in range(25):
        t = i / 20
        joints.append([t + .002, *[offset + i / 100] * 7])
        motion.append([t + .002, t + .001, *[offset + .3 + i / 100] * 7, t, -2, -3])
    table(path / "joints.csv", joints)
    table(path / "motion.csv", motion)
    counts = {}
    for c in views:
        video = cv2.VideoWriter(str(path / f"{c}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
        assert video.isOpened()
        frames = [["frame_index", "timestamp"]]
        try:
            for i in range(25):
                if c == "wrist" and i in missing:
                    continue
                frames.append([len(frames) - 1, i / 20 + .002])
                color = ((0, i * 8, 240), (240, i * 8, 0), (0, 220, i * 8))[views.index(c) % 3]
                video.write(np.full((48, 64, 3), color, np.uint8))
        finally:
            video.release()
        table(path / f"{c}_frames.csv", frames)
        counts[c] = len(frames) - 1
    save(path / "quality.json", dict(valid=True, errors=[], duration_sec=1.21,
                                     training_rows=23 - len(missing)))
    save(path / "meta.json", dict(
        episode_id=name, language=language, joint_sample_source="encoder", motion_file="motion.csv",
        schema_version=2, training_candidate=True, num_frames=25, duration_sec=1.202, fps=20,
        cameras=list(views), frame_counts=counts,
        timestamp_files={c: f"{c}_frames.csv" for c in views},
        config_sha256=hashlib.sha256((path / "config.json").read_bytes()).hexdigest()))
    return path


class TestPublication(unittest.TestCase):
    def test_publish_never_replaces_an_empty_directory(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            source = Path(temp) / "complete"
            target = Path(temp) / "concurrent"
            source.mkdir()
            target.mkdir()
            with self.assertRaises(FileExistsError):
                publish(source, target)
            self.assertTrue(source.is_dir())
            publish(source, Path(temp) / "fresh")
            self.assertTrue((Path(temp) / "fresh").is_dir())


@unittest.skipUnless(HAS_DATASET, "requires isolated train environment")
class TestConversion(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / "raw"
        self.output = Path(temp.name) / "converted"
        self.path = fixture(self.raw)

    def test_viewer_worker_converts_selected_sources_and_validates(self):
        from train.viewer.__main__ import Viewer

        fixture(self.raw, "episode_002")
        labels = self.raw.parent / "labels.json"
        with (Viewer(0, self.raw, None, labels, self.output) as server,
              patch("train.viewer.jobs.PYTHON", Path(sys.executable)),
              patch("train.viewer.jobs.needs_setup", return_value=False)):
            sources = {c["source"]: c for c in server.summaries(server.library)}
            server.jobs.start(dict(action="convert", name="export", fps=10, sources=["episode_002"]), sources)
            server.jobs.thread.join(120)
            state = server.jobs.snapshot()
            self.assertEqual(state["status"], "done", state)
            self.assertTrue(any("通过 · 快检" in line for line in state["log"]))
            self.assertTrue(any("视频抽检" in line for line in state["log"]))
            clip, = server.clips
            self.assertEqual(clip.source, "episode_002")
            self.assertEqual(clip.series["fps"], 10)
            self.assertEqual(clip.errors, [])
            self.assertTrue((self.output / "export/source_map.json").is_file())
            self.assertFalse(labels.exists())
            server.jobs.start(dict(action="validate", key="export"), sources)
            server.jobs.thread.join(120)
            state = server.jobs.snapshot()
            self.assertEqual(state["status"], "done", state)
            self.assertTrue(any("通过 · 完整验证" in line for line in state["log"]))

    def test_configured_views_and_reordered_source(self):
        for views in (("overhead",), ("front", "左侧", "side-2")):
            with self.subTest(views=views):
                path = fixture(self.raw, "episode_views_" + str(len(views)), views=views)
                other = fixture(self.raw, path.name + "_b", views=views[::-1])
                output = self.output / str(len(views))
                report = convert(self.raw, output, [path.name, other.name])
                self.assertEqual(list(report["shapes"]), list(views))
                check = validate(self.raw, output)
                self.assertEqual(set(check["max_rgb_mae"]), set(views))
                self.assertEqual(check["frames"], 46)
                ds = LeRobotDataset(REPO, root=output, video_backend="pyav")
                self.assertEqual(set(ds.meta.video_keys), {image_key(c) for c in views})
                for c in views:
                    self.assertEqual(tuple(ds[0][image_key(c)].shape), (3, 48, 64))

    def test_incompatible_views_require_separate_datasets(self):
        for i, views in enumerate((("top",), ("chest", "left"))):
            other = fixture(self.raw, f"episode_mix{i}", views=views)
            with self.assertRaisesRegex(ValueError, "incompatible camera names"):
                convert(self.raw, self.output, [self.path.name, other.name])
            self.assertFalse(self.output.exists())

    def test_view_names_and_snapshot_must_match_before_io(self):
        path = self.path / "meta.json"
        original = read_json(path)
        for names in ([], ["chest", "chest"], ["../outside"], ["wrist"], ["chest", "WRIST"]):
            with self.subTest(names=names):
                save(path, {**original, "cameras": names})
                with self.assertRaisesRegex(ValueError, "相机"):
                    convert(self.raw, self.output, dry_run=True)

    def test_third_view_has_its_own_time_and_quality_checks(self):
        path = fixture(self.raw, "episode_extra", views=("left", "front", "side"))
        side = path / "side_frames.csv"
        lines = side.read_text().splitlines()
        lines[2] = "1,0.002"
        side.write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "side_frames"):
            convert(self.raw, self.output, [path.name])
        self.assertFalse(self.output.exists())

    def test_real_api_and_windows(self):
        second = fixture(self.raw, "episode_002", "Pick the screwdriver", missing=(10,), offset=1)
        meta = second / "meta.json"
        save(meta, {**read_json(meta), "success": False})
        report = convert(self.raw, self.output)
        records = report["episodes"]
        self.assertEqual([r["frames"] for r in records], [23, 10, 12])
        self.assertEqual([r["outcome"] for r in records], ["unknown", "failure", "failure"])
        self.assertEqual([r["source"] for r in records], [self.path.name, second.name, second.name])
        result = validate(self.raw, self.output)
        self.assertEqual(result["tasks"], {"夹起螺丝刀": 0, "Pick the screwdriver": 1})
        self.assertEqual(result["frames"], 45)
        ds = LeRobotDataset(REPO, root=self.output, video_backend="pyav")
        first = ds[0]
        self.assertEqual(first["task"], "夹起螺丝刀")
        np.testing.assert_allclose(first["observation.state"], [0.] * 7)
        np.testing.assert_allclose(first["action"], [.31] * 7)
        self.assertGreater(first[image_key("chest")][0].mean(), .8)
        self.assertGreater(first[image_key("wrist")][2].mean(), .8)
        self.assertAlmostEqual(ds[33]["action"][0].item(), 1.42, places=5)
        self.assertEqual(ds[33]["frame_index"].item(), 0)
        self.assertEqual(ds[33]["timestamp"].item(), 0.)
        self.assertGreater(ds[33][image_key("wrist")][1].mean(), .29)

    def test_default_names_and_earlier_export_readback(self):
        report = convert(self.raw, self.output, cpu=True)
        self.assertEqual(REPO, "local/armvla")
        self.assertEqual(report["robot_type"], "single_arm_7d")
        mapping = self.output / "source_map.json"
        self.assertEqual(read_json(mapping), report)
        earlier = mapping.rename(self.output / "earlier.json")
        self.assertEqual(validate(self.raw, self.output)["frames"], report["total_frames"])
        self.assertTrue(earlier.is_file())
        self.assertFalse(mapping.exists())

    def test_configurable_rate(self):
        fixture(self.raw, "episode_002")
        report = convert(self.raw, self.output, fps=10, robot_type="custom_arm")
        self.assertEqual(validate(self.raw, self.output)["frames"], 22)
        self.assertEqual(report["robot_type"], "custom_arm")
        self.assertEqual(report["fps"], 10)

    def test_short_segments_at_30hz(self):
        fixture(self.raw, "episode_002")
        report = convert(self.raw, self.output, fps=30)
        self.assertGreater(len(report["episodes"]), 2)
        self.assertEqual(validate(self.raw, self.output)["frames"], report["total_frames"])

    def test_viewer_reuses_source_without_sharing_segment_errors(self):
        from train.viewer import data
        fixture(self.raw, "episode_split", missing=(1,))
        report = convert(self.raw, self.output, ["episode_split"], cpu=True)
        report["episodes"][0]["task"] = "wrong"
        save(self.output / "source_map.json", report)
        with patch.object(data, "load_joint_table", wraps=data.load_joint_table) as read:
            first, rest = data.load(self.raw, self.output)
            read.assert_called_once()
        self.assertIn("任务文本不匹配", first.errors)
        self.assertEqual(rest.errors, [])
        self.assertEqual(len(rest.series["time"]), 21)
        self.assertEqual(rest.segment, 1)

    def test_streaming_singleton_stats_and_batched_readback(self):
        from lerobot.datasets.dataset_writer import DatasetWriter
        from train.convert.validate import check_local_shards

        other = fixture(self.raw, "episode_split", missing=(1,))
        modes = []
        with patch.object(DatasetWriter, "_save_image", side_effect=AssertionError("PNG path used")):
            report = convert(self.raw, self.output, [other.name], cpu=True, on_mode=modes.append)
        self.assertEqual([r["frames"] for r in report["episodes"]], [1, 21])
        self.assertEqual(modes, ["解码 CPU · 编码 CPU H.264"])
        self.assertFalse(list(self.output.rglob("*.png")))
        windows = {"action": [-.05, 0, .05]}
        ds = LeRobotDataset(REPO, root=self.output, video_backend="pyav", delta_timestamps=windows)
        reader = check_local_shards(self.output, report["episodes"], windows)
        for camera in ("chest", "wrist"):
            key = image_key(camera)
            self.assertEqual(int(ds.meta.stats[key]["count"].item()), 22 * 48 * 64)
        for start in range(0, len(ds), 6):
            indices = list(range(start, min(start + 6, len(ds))))
            for expected, actual in zip(ds.__getitems__(indices), reader.get_items(indices), strict=True):
                for key in expected:
                    if key == "task":
                        self.assertEqual(actual[key], expected[key])
                    else:
                        np.testing.assert_array_equal(actual[key].numpy(), expected[key].numpy())

    def test_codec_probe_allows_independent_fallback(self):
        from types import SimpleNamespace
        from train.convert import codecs
        from train.convert.raw import inspect_batch
        sources = inspect_batch(self.raw, None, 20)
        with (patch.object(codecs, "hwdevices_available", return_value=["cuda"]),
              patch.object(codecs, "decode", side_effect=RuntimeError("decoder unavailable")),
              patch.object(codecs.av, "codecs_available", {"h264_nvenc"}),
              patch("lerobot.configs.video.RGBEncoderConfig", side_effect=lambda **kw: SimpleNamespace(**kw)),
              patch.object(codecs, "probe_encoder") as probe):
            device, encoder = codecs.select_codecs(sources, 20)
            self.assertIsNone(device)
            self.assertEqual(encoder.vcodec, "h264_nvenc")
            probe.side_effect = ValueError("encoder unavailable")
            device, encoder = codecs.select_codecs(sources, 20)
            self.assertIsNone(device)
            self.assertEqual(encoder.vcodec, "h264")
            self.assertEqual(probe.call_count, 2)

    def test_failed_hardware_retry_is_clean(self):
        from train.convert import to_lerobot
        from train.convert.codecs import select_codecs
        cpu = select_codecs([], 20, cpu=True)
        attempts = []
        original = to_lerobot.write_dataset

        def attempt(root, sources, report, decoder, encoder, progress):
            attempts.append(root)
            if decoder:
                root.mkdir()
                (root / "partial").touch()
                raise RuntimeError("device lost")
            self.assertFalse(attempts[0].exists())
            return original(root, sources, report, decoder, encoder, progress)

        modes = []
        with (patch.object(to_lerobot, "select_codecs", side_effect=[("cuda", cpu[1]), cpu]),
              patch.object(to_lerobot, "write_dataset", side_effect=attempt)):
            convert(self.raw, self.output, on_mode=modes.append)
        self.assertEqual(len(attempts), 2)
        self.assertIn("device lost", modes[1])
        self.assertNotIn("GPU", modes[-1])
        self.assertFalse((self.output / "partial").exists())
        self.assertEqual(validate(self.raw, self.output)["frames"], 23)

    def test_streaming_one_pass_and_physical_shards(self):
        from train.convert import raw
        from train.viewer.data import load
        from train.viewer.media import inspect_videos
        other = fixture(self.raw, "episode_split", missing=(1, 5, 10))
        times = {}
        with patch.object(raw, "decode", wraps=raw.decode) as opened:
            report = convert(self.raw, self.output, [other.name], cpu=True, on_timing=times.update)
        self.assertEqual(opened.call_count, 2)
        self.assertEqual(set(times), {"decode", "encode", "stats", "write", "check"})
        self.assertEqual(len(report["episodes"]), 4)
        self.assertEqual(len(list(self.output.rglob("*.mp4"))), 2)
        self.assertEqual(len(list((self.output / "data").rglob("*.parquet"))), 1)
        raw_clip = next(c for c in load(self.raw) if c.source == other.name)
        self.assertEqual(raw_clip.estimates[20], dict(frames=report["total_frames"], segments=4))
        clips = load(self.raw, self.output)
        videos = inspect_videos(clips)
        self.assertTrue(all(not clip.errors for clip in clips))
        for path, video in videos.items():
            self.assertIsNone(video.pts)
            with av.open(str(path)) as original:
                expected = [frame.pts for frame in original.decode(video=0)]
            try:
                video.preview(len(expected) - 1)
                self.assertEqual(video.pts, expected)
            finally:
                video.close()
        self.assertEqual(validate(self.raw, self.output)["episodes"], 4)

    def test_export_rejects_unselected_tail_and_bad_video_before_publish(self):
        from train.convert import raw
        original = raw.decode

        def extra(path, shape, device=None):
            for frame in original(path, shape, device):
                yield frame
            yield frame

        with patch.object(raw, "decode", side_effect=extra):
            with self.assertRaisesRegex(ValueError, "decoded 26"):
                convert(self.raw, self.output, cpu=True)
        self.assertFalse(self.output.exists())
        with patch("train.convert.writer.check_video", side_effect=ValueError("RGB mismatch")):
            with self.assertRaisesRegex(ValueError, "RGB mismatch"):
                convert(self.raw, self.output, cpu=True)
        self.assertFalse(self.output.exists())

    def test_spatial_rgb_moments_and_video_samples(self):
        from train.convert.writer import check_video, rgb_stats
        data = np.array([[0, 40, 255], [1, 40, 120], [91, 40, 51]], dtype=np.uint8)
        stats = rgb_stats(np.stack([np.bincount(c, minlength=256) for c in data.T]))
        for key in ("mean", "std", "min", "max"):
            np.testing.assert_allclose(stats[key].ravel(), getattr(data, key)(axis=0)/255)
        np.testing.assert_allclose(stats["q50"].ravel(), np.median(data, axis=0)/255)
        convert(self.raw, self.output, cpu=True)
        path = next(self.output.rglob("*.mp4"))
        with self.assertRaisesRegex(ValueError, "packet count"):
            check_video(path, 20, 22, {})
        with self.assertRaisesRegex(ValueError, "RGB mismatch"):
            check_video(path, 20, 23, {11: np.zeros((12, 16, 3), dtype=np.uint8)})

    def test_validation_decodes_unselected_tail_once(self):
        from train.convert import raw
        convert(self.raw, self.output, cpu=True)
        original = raw.decode
        opened = []

        def extra(path, shape, device=None):
            opened.append(path)
            for frame in original(path, shape, device):
                yield frame
            if path.stem == "wrist":
                yield frame

        with patch.object(raw, "decode", side_effect=extra):
            with self.assertRaisesRegex(ValueError, "decoded 26"):
                validate(self.raw, self.output)
        self.assertEqual(len(opened), 2)

    def test_single_frame_segment(self):
        other = fixture(self.raw, "episode_short", missing=(1,))
        report = convert(self.raw, self.output, [other.name])
        self.assertEqual(report["episodes"][0]["frames"], 1)
        self.assertEqual(validate(self.raw, self.output)["episodes"], 2)

    def test_missing_shards_never_trigger_hub_fallback(self):
        convert(self.raw, self.output)
        with (patch("lerobot.datasets.dataset_metadata.LeRobotDatasetMetadata._resolve_revision",
                    side_effect=AssertionError("Hub revision lookup")),
              patch("lerobot.datasets.lerobot_dataset.snapshot_download",
                    side_effect=AssertionError("Hub download"))):
            for pattern in ("videos/*/*/*.mp4", "data/*/*.parquet", "meta/episodes/*/*.parquet"):
                with self.subTest(pattern=pattern):
                    path = next(self.output.glob(pattern))
                    moved = path.with_suffix(".missing")
                    path.rename(moved)
                    try:
                        with self.assertRaisesRegex(ValueError, "missing"):
                            validate(self.raw, self.output)
                        self.assertFalse(path.exists())
                    finally:
                        moved.rename(path)

    def test_dry_run_and_selection(self):
        fixture(self.raw, "episode_bad", language=" ")
        report = convert(self.raw, self.output, [self.path.name], fps=10, dry_run=True)
        self.assertEqual(report["total_frames"], 11)
        self.assertFalse(self.output.exists())
        for names in (None, ["episode_absent"], [self.path.name] * 2):
            with self.assertRaises(ValueError):
                convert(self.raw, self.output, names)
        self.assertFalse(self.output.exists())

    def test_missing_files_and_corrupt_video_reported_together(self):
        (self.path / "motion.csv").unlink()
        other = fixture(self.raw, "episode_002")
        (other / "chest.mp4").write_bytes(b"bad")
        with self.assertRaises(ValueError) as err:
            convert(self.raw, self.output)
        for name in (self.path.name, other.name, "motion.csv", "chest.mp4"):
            self.assertIn(name, str(err.exception))
        self.assertFalse(self.output.exists())

    def test_inconsistent_video_count(self):
        frames = self.path / "wrist_frames.csv"
        frames.write_text("\n".join(frames.read_text().splitlines()[:-1]))
        path = self.path / "meta.json"
        meta = read_json(path)
        meta["frame_counts"]["wrist"] -= 1
        save(path, meta)
        with self.assertRaisesRegex(ValueError, "decoded 25"):
            convert(self.raw, dry_run=True)

    def test_misalignment_nonfinite_and_timestamps(self):
        for file, col, value in (("motion", 0, ".07"), ("motion", 1, ".1"),
                                 ("motion", 3, "nan"), ("joints", 1, "5"),
                                 ("joints", 1, "inf"), ("wrist_frames", 1, ".002"),
                                 ("chest_frames", 0, "2")):
            with self.subTest(file=file, col=col, value=value):
                path = self.path / f"{file}.csv"
                before = path.read_bytes()
                rows = list(csv.reader(path.read_text().splitlines()))
                rows[2][col] = value
                table(path, rows)
                with self.assertRaises(ValueError):
                    convert(self.raw, dry_run=True)
                path.write_bytes(before)

    def test_quality_snapshot_and_eligibility(self):
        for file, key, value in (("quality", "valid", False), ("quality", "duration_sec", 8),
                                 ("quality", "training_rows", 12),
                                 ("meta", "joint_sample_source", "command"),
                                 ("meta", "training_candidate", False),
                                 ("meta", "schema_version", 1), ("config", "changed", True)):
            with self.subTest(key=key):
                path = self.path / f"{file}.json"
                before = path.read_bytes()
                save(path, {**read_json(path), key: value})
                with self.assertRaises(ValueError):
                    convert(self.raw, dry_run=True)
                path.write_bytes(before)

    def test_no_overwrite_or_partial_publish(self):
        with patch("train.convert.to_lerobot.write_dataset", side_effect=RuntimeError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "disk full"):
                convert(self.raw, self.output)
        self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            convert(self.raw, self.raw / "unsafe")
        self.output.mkdir()
        marker = self.output / "keep"
        marker.write_bytes(b"untouched")
        with self.assertRaises(FileExistsError):
            convert(self.raw, self.output)
        self.assertEqual(marker.read_bytes(), b"untouched")
