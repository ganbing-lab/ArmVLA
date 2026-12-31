"""Workbench routing and lifecycle without opening devices or installing optional environments."""
import io
from pathlib import Path
from queue import Queue
import sys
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
        values = dict(raw="数据 & 示例", labels="标注.json", paired="", full=True,
                      dataset="导出", plan="计划.json", predictions="预测.jsonl", horizon="8", fraction="0.25")
        for action in ("editor", "viewer", "analytics"):
            args = wb.command(action, values, "out")
            self.assertEqual(args[args.index("--raw")+1], str(wb.ROOT / values["raw"]))
        self.assertIn("--managed", wb.command("viewer", values, None))
        self.assertIn("--full-video", wb.command("analytics", values, "out"))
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
        self.assertEqual(len(self.app.tabs), 8)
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
        app.start("editor")
        app.start("analytics")
        app.start("viewer")
        app.start("示教采集")
        self.assertEqual(popen.call_count, 2)
        app.events.put(("编辑", 0))
        app.poll()
        self.assertIsNone(app.result)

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
        app.start("convert")
        self.assertEqual([c.args[0] for c in browser.call_args_list],
                         ["http://127.0.0.1:4321/", "http://127.0.0.1:4321/#convert"])
        app.stop_viewer()
        self.assertTrue(proc.stdin.closed)
        app.events.put(("查看器", 0))
        app.poll()
        self.assertIsNone(app.url)
        self.assertFalse(app.jobs)
