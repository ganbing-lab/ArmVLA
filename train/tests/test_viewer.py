"""End-to-end fixtures for the local review tool. Never touch a real label file."""
import csv
import hashlib
import json
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from collect.timestamps import DEFAULT_NAMES
from collect.telemetry import header, UNITS
from train.convert.publish import publish
from train.observations import VECTOR_COLUMNS

try:
    import av
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
except ModuleNotFoundError:
    av = None
else:
    from train.viewer.__main__ import Handler, Labels, Viewer
    from train.viewer.data import load


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(rows)


def movie(path, count, channel):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=20)
        stream.width = stream.height = 32
        for i in range(count):
            pixels = np.zeros((32, 32, 3), dtype="uint8")
            pixels[:, :, channel % 3] = 80 + (i % 10) * 15 + 16 * (channel // 3)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        out.mux(stream.encode())


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pylist(rows)
    for col in VECTOR_COLUMNS.values():
        if col in t.column_names:
            t = t.set_column(t.column_names.index(col), col, t[col].cast(pa.list_(pa.float32(), 7)))
    pq.write_table(t, path)


@unittest.skipUnless(av, "Install train/viewer/requirements.txt for viewer integration tests")
class ViewerTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.raw, self.ds, self.labels = root / "raw", root / "ds", root / "labels.json"
        self.ep = self.raw / "episode_001"
        self.ep.mkdir(parents=True)
        self.times = [i / 20 + .002 for i in range(9)]
        self.state = [[i / 100] * 7 for i in range(9)]
        self.target = [[i / 100 + .5] * 7 for i in range(9)]
        table(self.ep / "joints.csv", [["timestamp", *DEFAULT_NAMES]] + [
            [t, *s] for t, s in zip(self.times, self.state)])
        self.telemetry = {key: [[k + i + j/10 for j in range(7)] for i in range(9)]
                          for k, key in enumerate(UNITS)}
        table(self.ep / "telemetry.csv", [header(DEFAULT_NAMES)] + [
            [t, *(rows[i][j] for j in range(7) for rows in self.telemetry.values())]
            for i, t in enumerate(self.times)])
        table(self.ep / "motion.csv", [
            ["timestamp", "command_timestamp", *["command_" + n for n in DEFAULT_NAMES],
             "controller_timestamp", "controller_1"]] + [
            [t, t-.001, *a, t-.0015, 0] for t, a in zip(self.times, self.target)])
        write(self.ep / "quality.json", dict(valid=True, duration_sec=.41, training_rows=7, errors=[]))

    def test_managed_service_exits_on_parent_eof(self):
        import subprocess
        import sys

        self.prepare()
        result = subprocess.run(
            [sys.executable, "-m", "train.viewer", "--managed", "--port", "0", "--no-open",
             "--raw", str(self.raw), "--labels", str(self.labels)],
            input=b"", capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout.strip(), rb"^http://127\.0\.0\.1:[1-9]\d*/$")

    def prepare(self, cams=("chest", "wrist"), shift=1, segment=0):
        config = self.ep / "config.json"
        write(config, dict(cameras={c: dict(width=32, height=32, fps=20) for c in cams}))
        sha = hashlib.sha256(config.read_bytes()).hexdigest()
        task = "夹起螺丝刀"
        write(self.ep / "meta.json", dict(episode_id=self.ep.name, schema_version=2, cameras=cams,
              duration_sec=.402, motion_file="motion.csv", telemetry_file="telemetry.csv",
              timestamp_files={c: f"{c}_frames.csv" for c in cams},
              language=task, joint_sample_source="encoder", training_candidate=True, num_frames=9,
              fps=20, frame_counts={c: 9 for c in cams}, config_sha256=sha))
        self.ds.mkdir(exist_ok=True)
        features = {name: dict(names=DEFAULT_NAMES, dtype="float32", shape=[7])
                    for name in VECTOR_COLUMNS.values()}
        ep = dict(episode_index=0, length=7, dataset_from_index=0, dataset_to_index=7,
                  **{"data/chunk_index": 0, "data/file_index": 0})
        for j, c in enumerate(cams):
            table(self.ep / (c + "_frames.csv"), [["frame_index", "timestamp"],
                  *enumerate(t + .0001*j for t in self.times)])
            movie(self.ep / (c + ".mp4"), 9, j)
            key = "observation.images." + c
            features[key] = dict(dtype="video", shape=[32, 32, 3])
            prefix = "videos/" + key
            for k, v in dict(chunk_index=0, file_index=0, from_timestamp=0, to_timestamp=.35).items():
                ep[prefix + "/" + k] = v
            movie(self.ds / prefix / "0.mp4", 7, j)
        start = self.times[0] + .0001*(len(cams)-1)
        write(self.ds / "source_map.json", dict(fps=20, total_frames=7, telemetry_units=UNITS, episodes=[dict(
            episode_index=0, frames=7, source=self.ep.name, task=task, config_sha256=sha,
            test_only=False, display_name=self.ep.name,
            segment=segment, outcome="unknown", grid_start=start, grid_end=start+.3)]))
        parquet(self.ds / "meta/episodes/0/0.parquet", [ep])
        parquet(self.ds / "meta/tasks.parquet", [dict(task=task, task_index=0)])
        parquet(self.ds / "data/0/0.parquet", [
            dict(index=i, episode_index=0, frame_index=i, timestamp=i/20, task_index=0,
                 action=self.target[i+shift], **{"observation.state": self.state[i]},
                 **{VECTOR_COLUMNS[k]: v[i] for k, v in self.telemetry.items()}) for i in range(7)])
        write(self.ds / "meta/info.json", dict(codebase_version="v3.0", fps=20, total_episodes=1,
              total_tasks=1, total_frames=7, features=features, data_path="data/{chunk_index}/{file_index}.parquet",
              video_path="videos/{video_key}/{file_index}.mp4"))

    def test_job_speed_eta_and_stage_reset(self):
        self.prepare()
        with Viewer(0, self.raw, None, self.labels) as server:
            jobs = server.jobs
            jobs.state = dict(status="running", stage="准备", done=0, total=0, log=[])
            jobs.started = 0
            with patch("train.viewer.jobs.monotonic", return_value=5):
                jobs.update("转换", mode="解码 CPU · 编码 GPU NVENC")
                self.assertNotIn("eta", jobs.snapshot())
            jobs.update("转换", done=25, total=100)
            with patch("train.viewer.jobs.monotonic", return_value=10):
                current = jobs.snapshot()
                self.assertEqual(current["speed"], 5)
                self.assertEqual(current["eta"], 15)
                self.assertIn("NVENC", current["mode"])
                jobs.update("转换", done=100, total=100)
                jobs.update("验证", mode="CPU")
                self.assertNotIn("speed", jobs.snapshot())
                self.assertIn("20.0 帧/秒", jobs.snapshot()["log"][-1])

    def test_cancelled_responses_do_not_retry(self):
        for error in (ConnectionAbortedError(10053, "aborted"), BrokenPipeError(), ConnectionResetError()):
            for part in ("headers", "body"):
                with self.subTest(error=error, part=part):
                    handler = object.__new__(Handler)
                    handler.send_response = Mock()
                    handler.send_header = Mock()
                    handler.end_headers = Mock(side_effect=error if part == "headers" else None)
                    handler.wfile = Mock()
                    handler.wfile.write.side_effect = error
                    handler.send_data(b"jpeg", "image/jpeg")
                    self.assertTrue(handler.close_connection)
                    handler.send_response.assert_called_once_with(200)
                    self.assertEqual(handler.wfile.write.call_count, int(part == "body"))

    def test_auto_discovery_and_switching(self):
        self.prepare()
        root = self.raw.parent / "exports"
        publish(self.ds, root)
        with Viewer(0, self.raw, None, self.labels, root, auto=True) as server:
            self.assertEqual(server.active.path, root)
            options = server.options(server.active)
            self.assertEqual(options["current"], ".")
            self.assertEqual(options["sources"][0]["estimates"][20], dict(frames=7, segments=1))
            self.assertEqual(len(server.clips[0].series["lr_action"]), 7)
            server.activate(None)
            self.assertEqual(len(server.clips[0].series["time"]), 9)
        write(root / "source_map.json", {})
        with Viewer(0, self.raw, None, self.labels, root, auto=True) as server:
            self.assertIsNone(server.active.path)

    def test_mapping_discovery_and_ambiguous_earlier_exports(self):
        from train.viewer.jobs import datasets, target

        self.prepare()
        root = self.raw.parent / "exports"
        group = root / "pick"
        group.mkdir(parents=True)
        path = group / "demo"
        publish(self.ds, path)
        mapping = path / "source_map.json"
        earlier = mapping.rename(path / "earlier.json")
        write(path / "notes.json", {"fps": 20, "episodes": []})
        self.assertEqual(datasets(root.resolve()), {"pick/demo": path.resolve()})
        with Viewer(0, self.raw, None, self.labels, root, auto=True) as server:
            self.assertEqual(server.active.path, path.resolve())
        self.assertFalse(mapping.exists())
        with self.assertRaisesRegex(ValueError, "已有数据集"):
            target(group.resolve(), "demo", "another")
        duplicate = path / "second.json"
        duplicate.write_bytes(earlier.read_bytes())
        with self.assertRaisesRegex(ValueError, "多份来源映射"):
            load(self.raw, path)
        mapping.write_bytes(earlier.read_bytes())
        self.assertEqual(load(self.raw, path)[0].errors, [])
        for file in (mapping, earlier, duplicate):
            file.unlink()
        self.assertEqual(datasets(root.resolve()), {})

    def test_existing_default_dataset_gets_separate_export_root(self):
        from contextlib import chdir
        self.prepare()
        root = self.raw.parent / "dataset"
        root.mkdir()
        publish(self.ds, root / "lerobot")
        with chdir(root.parent), Viewer(0, self.raw, None, self.labels, auto=True) as server:
            self.assertEqual(server.active.path, root / "lerobot")
            self.assertEqual(server.jobs.root, root / "lerobot-exports")
            self.assertIn(root / "lerobot", server.jobs.choices().values())

    def test_job_guards_and_failed_validation(self):
        self.prepare()
        root = self.raw.parent / "exports"
        body = dict(action="convert", name="demo", group="pick", sources=[self.ep.name], fps=20)
        with Viewer(0, self.raw, None, self.labels, root) as server:
            jobs = server.jobs
            sources = {c["source"]: c for c in server.summaries(server.library)}
            for bad in [dict(group="../x"), dict(name=".."), dict(name="CON"), dict(name="C:x"),
                        dict(name="a/b"), dict(fps=20.0), dict(fps=0), dict(sources=[]),
                        dict(sources=["episode_missing"]), dict(sources=[self.ep.name]*2),
                        dict(telemetry="load"), dict(telemetry=["load", "load"]), dict(telemetry=["unknown"]),
                        dict(telemetry=None), dict(successOnly=True), dict(action="validate", key="../ds")]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    jobs.start({**body, **bad}, sources)
            with patch("train.viewer.jobs.needs_setup", return_value=True):
                with self.assertRaisesRegex(ValueError, "确认安装"):
                    jobs.start(body, sources)
            self.assertFalse(root.exists())
            destination = root / "pick/demo"
            destination.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "已存在"):
                jobs.start(body, sources)
            destination.rmdir()
            gate = threading.Event()
            started = threading.Event()

            def reject(cmd, params):
                self.assertEqual(params["telemetry"], ["velocity", "current", "load"])
                Path(params["dataset"]).mkdir()
                started.set()
                gate.wait(5)
                raise RuntimeError("validation failed")

            server.labels.save(server.clips[0], "success", None)
            sources = {c["source"]: c for c in server.summaries(server.library)}
            with patch("train.viewer.jobs.needs_setup", return_value=False), patch.object(jobs, "command", reject):
                jobs.start(dict(body, successOnly=True), sources)
                try:
                    self.assertTrue(started.wait(5))
                    with self.assertRaisesRegex(ValueError, "已有任务"):
                        jobs.start(body, sources)
                finally:
                    gate.set()
                    jobs.thread.join(5)
            self.assertEqual(jobs.snapshot()["status"], "failed")
            self.assertIn("validation failed", jobs.snapshot()["log"][-1])
            self.assertEqual(list(destination.parent.iterdir()), [])
            self.assertIs(server.active, server.library)

    def test_analytics_uses_current_export_and_viewer_labels_without_setup(self):
        self.prepare()
        with (patch("train.viewer.jobs.ROOT", self.raw.parent),
              patch("train.viewer.jobs.needs_setup", return_value=True),
              Viewer(0, self.raw, self.ds, self.labels) as server):
            server.labels.save(server.clips[0], "success", None)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = "http://" + server.host
            instance = server.instance
            try:
                request = Request(url + f"/api/{instance}/job",
                                  b'{"action":"analysis","full":true,"output":"ignored"}',
                                  {"Content-Type": "application/json", "Origin": url})
                with urlopen(request, timeout=5) as response:
                    job = json.load(response)
                server.jobs.thread.join(15)
                state = server.jobs.snapshot()
                self.assertEqual(state["status"], "done", state)
                self.assertEqual(server.instance, instance)
                root = Path(state["path"])
                self.assertEqual(root.parent, self.raw.parent / "output")
                summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
                self.assertTrue(summary["full_video"])
                self.assertIn("paired", summary)
                self.assertEqual(summary["items"][0]["outcome"], "success")
                with urlopen(url + "/api/report/" + job["id"], timeout=5) as response:
                    self.assertIn("sandbox allow-scripts", response.headers["Content-Security-Policy"])
                    self.assertEqual(response.read(), (root / "index.html").read_bytes())
                with self.assertRaises(HTTPError):
                    urlopen(url + "/api/report/unknown", timeout=5)
            finally:
                server.shutdown()
                thread.join()

    def test_job_api_origin_and_stale_instances(self):
        self.prepare()
        root = self.raw.parent / "exports"
        root.mkdir()
        publish(self.ds, root / "pick")
        with Viewer(0, self.raw, None, self.labels, root) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = "http://" + server.host
            prefix = url + f"/api/{server.instance}/"
            try:
                def submit(origin):
                    request = Request(prefix + "job", b'{"action":"open","key":"pick"}',
                                      {"Content-Type": "application/json", "Origin": origin})
                    with urlopen(request, timeout=5) as response:
                        self.assertEqual(response.status, 202)
                        return json.load(response)
                with self.assertRaises(HTTPError) as error:
                    submit("http://invalid.test")
                self.assertEqual(error.exception.code, 403)
                self.assertEqual(submit(url)["status"], "running")
                server.jobs.thread.join(5)
                with urlopen(url + "/api/job", timeout=5) as response:
                    self.assertEqual(json.load(response)["status"], "done")
                self.assertEqual(server.active.path, root / "pick")
                with self.assertRaises(HTTPError):
                    submit(url)
                with self.assertRaises(HTTPError):
                    urlopen(prefix + "clip/0", timeout=5)
            finally:
                server.shutdown()
                thread.join()

    def test_startup_and_switch_only_read_headers(self):
        from train.viewer.media import Video

        self.prepare()
        real_open = av.open

        def header_only(*args, **kwargs):
            video = real_open(*args, **kwargs)
            wrapper = Mock(streams=video.streams)
            wrapper.__enter__ = Mock(return_value=wrapper)
            wrapper.__exit__ = Mock(side_effect=lambda *_: video.close())
            wrapper.decode.side_effect = AssertionError("unexpected startup decode")
            wrapper.demux.side_effect = AssertionError("unexpected packet scan")
            return wrapper

        with patch("av.open", side_effect=header_only):
            server = Viewer(0, self.raw, None, self.labels)
        with server:
            with patch("av.open", side_effect=header_only):
                server.activate(self.ds)
                server.activate(None)
                server.activate(self.ds)
            self.assertTrue(all(v.pts is None for v in server.videos.values()))
            clip, = server.clips
            path, indices = clip.media["raw", "chest"]
            video = server.videos[path]
            with patch.object(video, "_index", wraps=video._index) as build:
                with patch("av.open", wraps=av.open) as opened:
                    self.assertEqual(video.preview(0), video.preview(0))
                    opened.assert_called_once()
                build.assert_not_called()
                self.assertIsNone(video.container)
                for n in (0, 6, 2):
                    self.assertTrue(video.preview(indices[n]).startswith(b"\xff\xd8"))
                build.assert_called_once()
            self.assertTrue(all(v.pts is None for p, v in server.videos.items() if p != path))
            with self.assertRaisesRegex(ValueError, "帧率"):
                Video(path, fps=30)

    def test_packet_index_uses_display_order_and_rejects_mismatch(self):
        from train.viewer.media import Video
        from types import SimpleNamespace

        self.prepare()
        video = Video(self.ep / "wrist.mp4", fps=20)
        stream = SimpleNamespace(time_base=1/20)
        packets = [SimpleNamespace(pts=i, is_corrupt=False, size=4) for i in (0, 2, 1, 4, 3, 6, 5, 8, 7)]
        container = Mock()
        container.demux.return_value = packets
        self.assertEqual(video._index(container, stream), list(range(9)))
        packets[-1].pts = 9
        with self.assertRaisesRegex(ValueError, "时基"):
            video._index(container, stream)
        packets[-1].pts = 8
        with self.assertRaisesRegex(ValueError, "重复"):
            video._index(container, stream)
        packets.pop()
        with self.assertRaisesRegex(ValueError, "包数"):
            video._index(container, stream)

    def test_dynamic_views_and_seeking(self):
        for count in (1, 2, 3, 4, 5, 8):
            cams = ["front", "wrist", "侧面", "rear", "upper", "lower", "left", "right"][:count]
            self.prepare(cams)
            with self.subTest(count=count), Viewer(0, self.raw, self.ds, self.labels) as server:
                clip, = server.clips
                self.assertEqual(clip.errors, [])
                self.assertEqual(clip.series["cameras"], cams)
                self.assertEqual(clip.series["action"], self.target[1:8])
                self.assertEqual(clip.series["state"], self.state[:7])
                for key, rows in self.telemetry.items():
                    self.assertEqual(clip.series[key], rows[:7])
                    np.testing.assert_array_equal(clip.series["lr_" + key], np.float32(rows[:7]))
                for (_, c), (path, indices) in clip.media.items():
                    for n in (0, 6, 2, 3, 3):
                        pixel = Image.open(BytesIO(server.videos[path].preview(indices[n]))).getpixel((1, 1))
                        group, channel = divmod(cams.index(c), 3)
                        self.assertAlmostEqual(pixel[channel], 80 + n * 15 + 16 * group, delta=6)
            self.assertFalse(self.labels.exists())

    def test_raw_cycle_and_failed_qualification(self):
        self.prepare()
        write(self.ep / "quality.json", dict(valid=False, duration_sec=.41))
        clip, = load(self.raw)
        self.assertEqual(clip.series["action"], self.target)
        self.assertIn("采集质检未通过", clip.errors)
        self.assertEqual(clip.outcome, "unknown")

    def test_corrupt_telemetry_and_changed_export(self):
        self.prepare()
        path = self.ds / "data/0/0.parquet"
        data = pq.ParquetFile(path).read().to_pylist()
        data[1]["observation.current"][6] += 1
        parquet(path, data)
        self.assertIn("observation.current 与 RAW 不一致", load(self.raw, self.ds)[0].errors)
        (self.ep / "telemetry.csv").unlink()
        self.assertIn("telemetry.csv", str(load(self.raw)[0].errors))

    def test_bad_motion_and_missing_video(self):
        self.prepare()
        (self.ep / "chest.mp4").unlink()
        self.assertIn("chest.mp4", str(load(self.raw)[0].errors))
        table(self.ep / "motion.csv", [["broken"]])
        self.assertIn("motion.csv", str(load(self.raw)[0].errors))

    def test_bad_video_and_camera_time(self):
        self.prepare()
        (self.ep / "wrist.mp4").write_bytes(b"corrupt")
        with Viewer(0, self.raw, self.ds, self.labels) as server:
            self.assertIn("解码失败", str(server.clips[0].errors))
        table(self.ep / "wrist_frames.csv", [["frame_index", "timestamp"], [0, .1], [1, .1]])
        self.assertIn("时间戳", str(load(self.raw)[0].errors))

    def test_missing_raw_neighbors_in_shared_shard(self):
        self.prepare(["front"])
        info = self.ds / "meta/info.json"
        mapping = self.ds / "source_map.json"
        meta = self.ds / "meta/episodes/0/0.parquet"
        data = self.ds / "data/0/0.parquet"
        record, = json.loads(mapping.read_text(encoding="utf8"))["episodes"]
        ep, = pq.ParquetFile(meta).read().to_pylist()
        rows = pq.ParquetFile(data).read().to_pylist()
        episodes, records, values = [], [], []
        key = "videos/observation.images.front"
        for i in range(3):
            start = i * 7
            records.append(dict(record, source=f"episode_{i:03d}", episode_index=i))
            item = dict(ep, episode_index=i, dataset_from_index=start, dataset_to_index=start + 7)
            item[key+"/from_timestamp"] = start/20
            item[key+"/to_timestamp"] = (start+7)/20
            episodes.append(item)
            values.extend(dict(row, episode_index=i, index=start + row["index"]) for row in rows)
        write(info, dict(json.loads(info.read_text(encoding="utf8")), total_frames=21, total_episodes=3))
        write(mapping, dict(fps=20, total_frames=21, telemetry_units=UNITS, episodes=records))
        parquet(meta, episodes)
        parquet(data, values)
        movie(self.ds / key / "0.mp4", 21, 0)
        with Viewer(0, self.raw, self.ds, self.labels) as server:
            first, middle, last = server.clips
            self.assertTrue(first.errors and last.errors)
            self.assertEqual(middle.errors, [])
            self.assertEqual(middle.media["lr", "front"][1], range(7, 14))
        episodes[-1][key+"/from_timestamp"] = 0
        parquet(meta, episodes)
        with self.assertRaisesRegex(ValueError, "视频分片偏移异常"):
            load(self.raw, self.ds)

    def test_stale_quality_report(self):
        self.prepare()
        write(self.ep / "quality.json", dict(valid=True, duration_sec=.41, training_rows=9))
        self.assertIn("采集质检样本数不符", load(self.raw, self.ds)[0].errors)

    def test_action_shift_and_bad_segment(self):
        self.prepare(shift=0)
        self.assertIn("action 与 RAW 不一致", load(self.raw, self.ds)[0].errors)
        self.prepare(segment=-1)
        self.assertTrue(load(self.raw, self.ds)[0].errors)

    def test_labels_are_bound_to_the_recording_and_task(self):
        self.prepare()
        meta = self.ep / "meta.json"
        original = json.loads(meta.read_text(encoding="utf8"))
        def clip(recording_id=None, task=original["language"]):
            data = dict(original, language=task)
            if recording_id:
                data["recording_id"] = recording_id
            write(meta, data)
            item, = load(self.raw)
            self.assertFalse(item.errors)
            return item

        labels = Labels(self.labels, self.raw)
        labels.save(clip(), "success", None)
        self.assertEqual(labels.get(clip())["outcome"], "success")
        self.assertEqual(labels.get(clip(task="other"))["outcome"], "unknown")
        self.assertEqual(labels.get(clip("new"))["outcome"], "unknown")
        labels.save(clip("new"), "success", None)
        reopened = Labels(self.labels, self.raw)
        self.assertEqual(reopened.get(clip("new"))["outcome"], "success")
        self.assertEqual(reopened.get(clip("next"))["outcome"], "unknown")
        self.assertTrue(load(self.raw, self.ds)[0].errors)

    def test_decoder_eviction_and_reopening(self):
        from train.viewer.media import DecoderCache, Video

        self.prepare()
        cache = DecoderCache(capacity=1)
        a, b = (Video(self.ep / f"{name}.mp4", cache=cache) for name in ("chest", "wrist"))
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        a.preview(0)
        expected = a.preview(5)
        self.assertIsNotNone(a.container)
        b.preview(0)
        b.preview(3)
        self.assertIsNone(a.container)
        self.assertEqual(a.preview(5), expected)
        self.assertIsNone(b.container)

    def test_retry_if_worker_did_not_start(self):
        self.prepare()
        with Viewer(0, self.raw, None, self.labels) as server:
            jobs = server.jobs
            with patch("train.viewer.jobs.Thread.start", side_effect=RuntimeError("synthetic failure")):
                with self.assertRaisesRegex(ValueError, "synthetic failure"):
                    jobs.start({"action": "open", "key": ""}, {})
            self.assertEqual(jobs.snapshot()["status"], "failed")
            jobs.start({"action": "open", "key": ""}, {})
            jobs.thread.join(5)
            self.assertEqual(jobs.snapshot()["status"], "done")

    def test_local_labels_and_concurrent_edits(self):
        self.prepare()
        def snapshot():
            return {p: hashlib.sha256(p.read_bytes()).digest() for root in (self.raw, self.ds)
                    for p in root.rglob("*") if p.is_file()}

        before = snapshot()
        with self.assertRaises(ValueError):
            Viewer(0, self.raw, self.ds, self.raw / "unsafe.json")
        with Viewer(0, self.raw, self.ds, self.labels) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = "http://" + server.host
            try:
                def save(value, updated=None, origin=url, instance=server.instance, source=self.ep.name):
                    payload = json.dumps(dict(source=source, outcome=value, updated=updated)).encode()
                    headers = {"Origin": origin, "Content-Type": "application/json"}
                    with urlopen(Request(url + f"/api/{instance}/label/0", payload, headers), timeout=5) as response:
                        return json.load(response)["updated"]

                with urlopen(url + "/", timeout=5) as response:
                    html = response.read().decode("utf8")
                    self.assertIn("<title>机器人数据集查看器 · 轨迹验收</title>", html)
                    self.assertIn("机器人数据集查看器", html.split("<header>")[1].split("</header>")[0])
                with urlopen(url+"/api/catalog", timeout=5) as response:
                    self.assertEqual(json.load(response)["clips"][0]["task"], "夹起螺丝刀")
                with urlopen(url+f"/api/{server.instance}/frame/0/lr/1/6", timeout=5) as response:
                    self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                with self.assertRaises(HTTPError):
                    save("success", origin="http://other.invalid")
                with self.assertRaises(HTTPError):
                    save("failure", instance="deadbeef")
                with self.assertRaises(HTTPError):
                    save("failure", source="episode_002")
                self.assertFalse(self.labels.exists())
                v = save("success")
                with self.assertRaises(HTTPError):
                    save("failure")
                for expected in ("failure", "unknown"):
                    v = save(expected, v)
                    self.assertEqual(Labels(self.labels, self.raw).get(server.clips[0])["outcome"], expected)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(snapshot(), before)
