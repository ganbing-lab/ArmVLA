"""Offline upload selection, profile persistence and standalone window behaviour."""
import json
from pathlib import Path
import tempfile
from threading import Event
import time
import tkinter as tk
import unittest
from unittest.mock import Mock, patch

from collect.ui import upload as ui
from collect.ui import workbench
from collect.upload.plan import BLOCK, ROOT, Cancelled, prepare
from collect.upload.server import Profile, load_profiles, save_profiles


class Selection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.cancel = Event()

    def plan(self, source, kind="scripts", parent="/srv/服务器", name="demo"):
        return prepare(kind, str(source), parent, name, self.cancel, Mock())

    def test_project_scripts_preserve_modules_and_exclude_other_work(self):
        names = {i.name for i in self.plan(ROOT).items}
        self.assertTrue({"train/observations.py", "train/evaluation/training.py", "train/requirements-linux.txt",
                         "train/xvla/fit.py", "train/xvla/setup.sh", "train/xvla/train.sh",
                         "train/xvla/requirements.txt", "train/xvla/windows.py", "train/xvla/inputs.py",
                         "collect/telemetry.py", "collect/services/session.py", "train/analytics/report.js"} <= names)
        self.assertFalse(any(n.startswith(("dataset/", "output/", "collect/ui/", "train/tests/")) for n in names))

    def test_only_approved_script_inputs_and_no_private_key_material(self):
        for name in ("训练.py", "configs/model.yaml", "requirements-linux.txt", ".env", "weights.pt",
                     "dataset/raw/meta.json", "credentials.json", "venv/app.py", ".git/hook.py", "data.parquet",
                     "logs/info.json", "token.json", "episode_001/config.json", "data/clip.mp4"):
            file = self.home / name
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_text("fixture", encoding="utf8")
        plan = self.plan(self.home)
        self.assertEqual({i.name for i in plan.items}, {"训练.py", "configs/model.yaml", "requirements-linux.txt"})
        self.assertEqual(plan.target, "/srv/服务器/demo")
        self.assertEqual(len(self.plan(self.home / "训练.py").items), 1)
        with self.assertRaises(ValueError):
            self.plan(self.home / "credentials.json")
        (self.home / "train.py").write_bytes(b"#" * (BLOCK - 6) + b"PRIVATE KEY-----")
        with self.assertRaisesRegex(ValueError, "私钥"):
            self.plan(self.home)

    def test_dataset_keeps_structure_and_detects_missing_camera(self):
        contents = {"meta/info.json": dict(codebase_version="v3.0", fps=20, total_frames=20, total_episodes=1,
                                           features={"camera": {"dtype": "video"}}),
                    "meta/stats.json": {}, "source_map.json": dict(fps=20, total_frames=20,
                                                                     episodes=[{"test_only": True}])}
        for name in (*contents, "meta/tasks.parquet", "meta/episodes/chunk-000/file-000.parquet",
                     "data/chunk-000/file-000.parquet", "videos/camera/chunk-000/file-000.mp4", "train.py",
                     "password.json", "meta/extra.py"):
            file = self.home / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps(contents.get(name)), encoding="utf8")
        plan = self.plan(self.home, "dataset")
        self.assertEqual(len(plan.items), 7)
        self.assertEqual(plan.test_count, 1)
        self.assertIn("source_map.json", {i.name for i in plan.items})
        with self.assertRaisesRegex(ValueError, "LeRobot"):
            self.plan(self.home)
        (self.home / "videos/camera/chunk-000/file-000.mp4").unlink()
        with self.assertRaisesRegex(ValueError, "缺少相机"):
            self.plan(self.home, "dataset")

    def test_paths_cancellation_and_source_changes(self):
        item = self.home / "example.py"
        item.touch()
        plan = self.plan(item)
        item.write_text("changed", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "变动"):
            plan.source(plan.items[0])
        for parent, name in [("relative", "x"), ("/a/../b", "x"), ("/a", "../x"), ("/a", ".hidden"),
                             ("/a", ""), ("/a", "a\\b"), ("/a", "a\nb")]:
            with self.assertRaises(ValueError):
                self.plan(item, parent=parent, name=name)
        self.cancel.set()
        with self.assertRaises(Cancelled):
            self.plan(item)

    def test_profiles_are_separate_and_do_not_contain_password_fields(self):
        profiles = {n: Profile(n, "2222", "user", scripts="/opt/code", dataset="/data")
                    for n in ["lan", "cloud"]}
        save_profiles(profiles, self.home)
        self.assertEqual(load_profiles(self.home), profiles)
        doc = json.loads((self.home / "servers.json").read_text(encoding="utf8"))
        self.assertEqual(set(doc["lan"]), {"host", "port", "user", "auth", "key", "scripts", "dataset"})
        for host, port in [("", "22"), ("a,b", "22"), ("user:pw@host", "22"), ("host:22", "22"), ("a", "-1"), ("b", "66000")]:
            with self.assertRaises(ValueError):
                Profile(host, port, "user").validate()

    def test_linked_entry_is_rejected(self):
        from stat import S_IFLNK
        from collect.upload.plan import local_stat

        entry = Mock()
        entry.lstat.return_value.st_mode = S_IFLNK
        with self.assertRaisesRegex(ValueError, "链接"):
            local_stat(entry)

    def test_optional_launcher(self):
        with patch.object(workbench, "find_spec", return_value=None), patch.object(workbench.shutil, "which",
                                                                                   return_value="uv.exe"):
            args = workbench.command("upload", {}, None)
            self.assertIn("--locked", args)
            self.assertEqual(args[-1], "collect.ui.upload")


class Desktop(unittest.TestCase):
    def setUp(self):
        try:
            with patch.object(ui, "load_profiles", return_value={}):
                self.app = ui.UploadWindow()
        except tk.TclError as exc:
            if "display" in str(exc):
                self.skipTest(str(exc))
            raise
        self.app.withdraw()
        self.addCleanup(self.app.destroy)
        self.app.update()

    def wait(self):
        deadline = time.monotonic() + 12
        while self.app.busy:
            self.app.update()
            time.sleep(.02)
            self.assertLess(time.monotonic(), deadline)

    def test_separate_preview_and_no_implicit_connection(self):
        app = self.app
        with patch.object(ui, "connect") as connect:
            app.project()
            app.values["scripts"].set("/code")
            app.values["dataset"].set("/dataset")
            app.preview()
            self.wait()
            self.assertEqual(app.plan.target, "/code/symarm")
            self.assertEqual(str(app.send["state"]), "normal")
            with patch.object(ui.messagebox, "askyesno", return_value=False):
                app.submit()
            app.tabs.select(1)
            app.update()
            self.assertIsNone(app.plan)
            self.assertEqual(str(app.send["state"]), "disabled")
            self.assertEqual(app.kind(), "dataset")
            self.assertEqual(app.sources["dataset"].get(), "")
            app.preview()
            self.wait()
            self.assertIn("选择上传来源", app.status.get())
            app.tabs.select(0)
            app.update()
            self.assertEqual(app.sources["scripts"].get(), str(ROOT))
            self.assertEqual(app.values["scripts"].get(), "/code")
            connect.assert_not_called()
