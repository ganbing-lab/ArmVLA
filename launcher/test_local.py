"""Local checkouts share the workbench entry point, never the GitHub update transaction."""
import contextlib
from io import StringIO
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from launcher import update as up


class LocalMode(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "项目 & local"
        self.home = self.root / ".symarm"
        self.home.mkdir(parents=True)
        self.enterContext(contextlib.redirect_stdout(StringIO()))
        self.enterContext(contextlib.redirect_stderr(StringIO()))
        self.enterContext(patch.object(up, "get", side_effect=AssertionError("Unexpected GitHub request")))
        self.enterContext(patch.object(up, "Changes", side_effect=AssertionError("Unexpected file transaction")))
        for name in up.REQUIRED | {"dataset/raw/test", "output/annotations.json", "train/.venv/test"}:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"3.11" if name == ".python-version" else b"local")
        self.run = self.enterContext(patch.object(up, "run"))
        self.local = up.LocalProject(self.home)

    def existing(self, folder):
        env = self.root / folder
        python = env / up.PYTHON
        python.parent.mkdir(parents=True)
        python.touch()
        (env / "pyvenv.cfg").touch()
        (env / "extra").write_bytes(b"custom")
        return python

    def test_fresh_environments_use_project_files(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.local.prepare(False)
        calls = [c.args for c in self.run.call_args_list]
        self.assertTrue(all(args[:2] == (self.root, self.home / "tools/uv.exe") for args in calls))
        self.assertEqual([args[-1] for args in calls if "venv" in args],
                         [self.root / ".venv", self.root / up.VIEWER])
        export = next(args for args in calls if "export" in args)
        self.assertIn("--locked", export)
        self.assertIn("upload", export)
        self.assertTrue(export[-1].is_relative_to(self.home))
        core, viewer = (args for args in calls if "pip" in args)
        self.assertEqual(core[-1], export[-1])
        self.assertIn("--require-hashes", core)
        self.assertEqual(viewer[-1], self.root / up.REQUIREMENTS)
        self.assertFalse((self.home / "app").exists())
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_existing_venvs_preserve_extras_and_do_not_sync_or_recreate(self):
        core, viewer = self.existing(".venv"), self.existing(up.VIEWER)
        self.local.prepare(False)
        calls = [c.args for c in self.run.call_args_list]
        self.assertFalse(any("sync" in args or "venv" in args or "--reinstall" in args for args in calls))
        self.assertEqual([a[a.index("--python") + 1] for a in calls if "pip" in a], [core, viewer])
        self.assertEqual((self.root / ".venv/extra").read_bytes(), b"custom")

    def test_offline_uses_project_working_directory(self):
        python = self.existing(".venv")
        self.local.prepare(True)
        self.run.assert_not_called()
        with patch.object(subprocess, "Popen") as popen:
            self.local.start(False)
            self.assertEqual(popen.call_args.args[0], [python, "-B", "-m", "collect.ui.workbench"])
            self.assertEqual(popen.call_args.kwargs["cwd"], self.root)

    def test_moving_project_does_not_rewrite_external_or_current_venvs(self):
        for folder, parent in ((".venv", self.root / "shared/uv"), (up.VIEWER, self.home)):
            self.existing(folder)
            runtime = parent / "python/cpython-3.11.15-windows-x86_64-none"
            (self.root / folder / "pyvenv.cfg").write_text(f"home = {runtime}\nuv = 0.12.0\n", encoding="utf8")
        self.local.prepare(True)
        self.run.assert_not_called()

    def test_moved_project_rebinds_only_to_its_own_python_offline(self):
        self.existing(".venv")
        old = self.root.parent / "上个目录/.symarm/python/cpython-3.11-windows-x86_64-none"
        old.mkdir(parents=True)
        (old / "python.exe").touch()  # The old copy still exists.
        cfg = self.root / ".venv/pyvenv.cfg"
        cfg.write_text(f"home = {old}\nuv = 0.12.0\n", encoding="utf8")
        for version in ("3.11.9", "3.11.15", "3.13.9"):
            python = self.home / f"python/cpython-{version}-windows-x86_64-none/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
        self.local.prepare(True)
        self.run.assert_called_once()
        args = self.run.call_args.args
        self.assertIn("--offline", args)
        self.assertIn("--allow-existing", args)
        self.assertNotIn("--clear", args)
        self.assertEqual(args[-2], self.home / "python/cpython-3.11.15-windows-x86_64-none/python.exe")
        self.assertEqual(args[-1], self.root / ".venv")

    def test_offline_fails_if_missing(self):
        with self.assertRaises(RuntimeError):
            self.local.prepare(True)
        self.run.assert_not_called()

    def test_partial_project_never_falls_back_to_remote_install(self):
        (self.root / "uv.lock").unlink()
        with self.assertRaisesRegex(ValueError, "uv.lock"):
            self.local.prepare(False)
        self.run.assert_not_called()

    def test_bad_venv_is_preserved(self):
        env = self.root / ".venv"
        env.mkdir()
        (env / "notes").write_bytes(b"user")
        with self.assertRaisesRegex(ValueError, "虚拟环境"):
            self.local.prepare(False, repair=True)
        self.assertEqual((env / "notes").read_bytes(), b"user")
        self.assertFalse(any("venv" in c.args or "pip" in c.args for c in self.run.call_args_list))

    def test_viewer_is_optional_for_workbench(self):
        self.existing(".venv")
        with patch.object(self.local, "dependencies", side_effect=[None, OSError("offline")]):
            self.local.prepare(False)
        self.assertTrue(self.local.warning)

    def test_repair_is_confined_to_dependencies(self):
        self.existing(".venv")
        self.existing(up.VIEWER)
        self.local.prepare(False, repair=True)
        self.assertEqual(sum("--reinstall" in c.args for c in self.run.call_args_list), 2)
        self.assertEqual((self.root / up.CONFIG).read_bytes(), b"local")

    def test_cancel_before_install(self):
        (self.home / "cancel").touch()
        with self.assertRaises(SystemExit):
            self.local.prepare(False)
        self.run.assert_not_called()
