"""Workbench routing and lifecycle without opening devices or installing optional environments."""
import io
from pathlib import Path
from queue import Queue
import sys
import tempfile
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

from collect.ui import workbench as wb


class Commands(unittest.TestCase):
    def test_hardware_modules_use_capture_interpreter(self):
        for name, module in wb.DEVICES.items():
            self.assertEqual(wb.command(name, {}, None), [sys.executable, "-m", "collect.ui." + module])
        self.assertIn("--capture-only", wb.command("virtual", dict(seconds="2", capture=True), "out"))
        self.assertIn(str(wb.TRAIN), wb.command("virtual", dict(seconds="2", capture=False), "out"))

    def test_routes_and_paths_are_separate_arguments(self):
        values = dict(raw="数据 & 示例", labels="标注.json",
                      dataset="导出", plan="计划.json", predictions="预测.jsonl", horizon="8", fraction="0.25")
        for action in ("editor", "viewer"):
            args = wb.command(action, values, "out")
            self.assertEqual(args[args.index("--raw")+1], str(wb.ROOT / values["raw"]))
        self.assertIn("--managed", wb.command("viewer", values, None))
        self.assertIn("--fraction", wb.command("plan", values, "out"))
        self.assertIn("--test-only", wb.command("test", values, "out"))
        self.assertNotIn("--fraction", wb.command("test", values, "out"))
        self.assertIn("--predictions", wb.command("score", values, "out"))
        self.assertIn("train.evaluation.training", wb.command("stats", values, "out"))
        with self.assertRaises(ValueError):
            wb.command("score", dict(values, plan=""), "out")

    def test_reader_reports_exit_after_last_line(self):
        events = Queue()
        proc = Mock(stdout=io.StringIO("第一行\n最后一行"))
        proc.wait.return_value = 7
        wb.collect_output(proc, "任务", events)
        self.assertEqual([events.get_nowait() for _ in range(3)],
                         [("任务", "第一行"), ("任务", "最后一行"), ("任务", 7)])


class Desktop(unittest.TestCase):
    def setUp(self):
        try:
            self.app = wb.Workbench()
        except tk.TclError as exc:
            if "display" in str(exc):
                self.skipTest(str(exc))
            raise
        self.app.withdraw()
        self.addCleanup(self.app.destroy)

    def test_menu_and_shared_fields(self):
        self.assertEqual(list(self.app.tabs), ["机械臂控制", "示教采集", "虚拟硬件测试", "数据集", "模型训练", "模型评估"])
        self.app.fields["raw"].set("输入")
        for name, button in self.app.tabs.items():
            button.invoke()
            self.assertEqual(self.app.heading["text"], name)
        self.assertEqual(self.app.fields["raw"].get(), "输入")

    @patch.object(wb.subprocess, "Popen")
    @patch.object(wb, "Thread")
    def test_exclusion_and_recovery(self, thread, popen):
        app = self.app
        app.start("示教采集")
        app.start("执行臂滑块")
        app.start("editor")
        popen.assert_called_once()
        app.events.put(("设备", 1))
        app.poll()
        self.assertFalse(app.jobs)
        with patch.object(wb, "has_recordings", return_value=True):
            app.start("editor")
        app.start("viewer")
        app.start("示教采集")
        self.assertEqual(popen.call_count, 2)
        app.events.put(("编辑", 0))
        app.poll()
        self.assertIsNone(app.result)

    def test_virtual_selection_and_separate_exports(self):
        app = self.app
        with tempfile.TemporaryDirectory() as tmp, patch.object(wb, "ROOT", Path(tmp)):
            out = wb.ROOT / "output/virtual-001"
            raw = out / "raw"
            (raw / "episode_001").mkdir(parents=True)
            (out / "report.json").write_text("{}")
            (wb.ROOT / "output/virtual-002/raw/episode_002").mkdir(parents=True)
            app.default_raw = str(wb.ROOT / "dataset/raw")
            app.select_raw(app.default_raw)
            job = wb.Job(Mock(), "virtual", out, {"capture": True})
            app.jobs["离线"] = job
            app.events.put(("离线", 0))
            app.poll()
            self.assertEqual(app.fields["raw"].get(), str(raw))
            values = {k: v.get() for k, v in app.fields.items()}
            args = wb.command("viewer", values, None)
            self.assertIn(str(out / "labels.json"), args)
            self.assertIn(str(out / "exports"), args)
            app.select_raw(app.default_raw)
            (Path(app.default_raw) / "episode_real").mkdir(parents=True)
            app.virtual_finished(job)
            self.assertEqual(app.fields["raw"].get(), app.default_raw)
            app.select_raw("custom")
            app.virtual_finished(job)
            self.assertEqual(app.fields["raw"].get(), "custom")
            app.latest_virtual()
            self.assertEqual(app.fields["raw"].get(), str(raw))

    @patch.object(wb.subprocess, "Popen")
    def test_missing_or_empty_raw_does_not_launch(self, launch):
        app = self.app
        with tempfile.TemporaryDirectory() as tmp, patch.object(wb, "VIEWER", Path(sys.executable)):
            for folder in (Path(tmp) / "missing", Path(tmp)):
                app.select_raw(folder)
                for action in ("viewer", "editor"):
                    app.start(action)
            launch.assert_not_called()
            log = app.log.get("1.0", "end")
            self.assertIn("最近虚拟录制", log)
            self.assertIn("没有找到 episode_", log)
            self.assertFalse((Path(tmp) / "missing").exists())

    def test_missing_viewer_and_unavailable_device(self):
        app = self.app
        with patch.object(wb, "VIEWER", Path("absent/python.exe")), patch.object(wb.subprocess, "Popen") as launch:
            app.start("viewer")
            launch.assert_not_called()
            launch.side_effect = OSError("模拟失败")
            app.start("执行臂滑块")
        self.assertFalse(app.jobs)
        log = app.log.get("1.0", "end")
        self.assertIn("docs/dataset_viewer.md", log)
        self.assertIn("模拟失败", log)

    @patch.object(wb.webbrowser, "open_new_tab")
    def test_managed_viewer(self, browser):
        app = self.app
        proc = Mock(stdin=io.BytesIO())
        values = {k: v.get() for k, v in app.fields.items()}
        app.jobs["查看器"] = wb.Job(proc, "viewer", Path("."), values)
        app.events.put(("查看器", "http://127.0.0.1:4321/"))
        app.poll()
        app.start("viewer")
        self.assertEqual([c.args[0] for c in browser.call_args_list],
                         ["http://127.0.0.1:4321/", "http://127.0.0.1:4321/"])
        app.stop_viewer()
        self.assertTrue(proc.stdin.closed)
        app.events.put(("查看器", 0))
        app.poll()
        self.assertIsNone(app.url)
        self.assertFalse(app.jobs)
