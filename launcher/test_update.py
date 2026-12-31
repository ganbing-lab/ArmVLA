"""Hardware- and network-free tests for the updater embedded in SymArm.exe."""
import contextlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from launcher import update as up

OLD, NEW = "a" * 40, "b" * 40


def bundle(revision, entries):
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.comment = revision.encode()
        for name, content in entries.items():
            archive.writestr(f"ArmVLA-{revision}/{name}", content)
    return data.getvalue()


class Packages(unittest.TestCase):
    def test_reject_unsafe_or_incomplete_downloads(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "stage"
            for bad in ("../escape", "collect/../escape", "collect/CON.txt", "collect/embedded:ads",
                        "collect/bad. ", "collect/CONFIG.YAML", "collect/X.py"):
                entries = dict.fromkeys(up.REQUIRED | {"collect/x.py", bad}, b"")
                with self.subTest(name=bad), self.assertRaises(ValueError):
                    up.unpack(bundle(NEW, entries), NEW, target)
            # ZipInfo normalizes backslashes on Windows. Exercise the raw archive bytes.
            data = bundle(NEW, dict.fromkeys(up.REQUIRED | {"collect/a!b"}, b""))
            with self.assertRaises(ValueError):
                up.unpack(data.replace(b"collect/a!b", b"collect/a\\b"), NEW, target)
            self.assertFalse((target.parent / "escape").exists())
            with self.assertRaises(ValueError):
                up.unpack(bundle(OLD, {"anything": ""}), NEW, target)
            with self.assertRaises(ValueError):
                up.unpack(bundle(NEW, {"collect/x.py": ""}), NEW, target)
            data = BytesIO()
            with ZipFile(data, "w") as archive:
                archive.comment = NEW.encode()
                entry = ZipInfo(f"ArmVLA-{NEW}/collect/x.py")
                entry.external_attr = stat.S_IFLNK << 16
                archive.writestr(entry, "target")
            with self.assertRaisesRegex(ValueError, "链接"):
                up.unpack(data.getvalue(), NEW, target)

    def test_only_accept_commit_ids(self):
        for response in (b"../master", b"x" * 40, b'{"message":"error"}'):
            with patch.object(up, "get", return_value=response), self.assertRaises(ValueError):
                up.latest()
        with patch.object(up, "get", return_value=NEW.encode()):
            self.assertEqual(up.latest(), NEW)


class Installation(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.app = self.home / "app"
        self.enterContext(contextlib.redirect_stdout(StringIO()))
        self.enterContext(contextlib.redirect_stderr(StringIO()))
        self.entries = dict.fromkeys(up.REQUIRED, b"contents")
        self.entries[".python-version"] = b"3.11"
        self.entries.update({"collect/obsolete.py": b"old", "dataset/test": b"remote",
                             "output/test": b"remote", "train/.venv/test": b"remote"})
        self.sha = OLD
        self.get = self.enterContext(patch.object(up, "get", side_effect=self.download))
        self.run = self.enterContext(patch.object(up, "run", side_effect=self.fake_run))
        self.installer = up.Installer(self.home)
        self.installer.prepare(offline=False)
        self.run.reset_mock()
        self.get.reset_mock()
        self.sha = NEW
        del self.entries["collect/obsolete.py"]
        self.entries["collect/fresh.py"] = b"fresh"
        self.entries[up.CONFIG] = b"new defaults"

    def download(self, url, *args):
        if url == up.HEAD:
            return self.sha.encode()
        self.assertEqual(url, up.ARCHIVE + self.sha)
        return bundle(self.sha, self.entries)

    def fake_run(self, cwd, *args):
        if "venv" in args:
            python = cwd / args[-1] / up.PYTHON
            python.parent.mkdir(parents=True, exist_ok="--allow-existing" in args)
            python.write_text(self.sha)

    def test_first_install_and_noop(self):
        for path in ("dataset/test", "output/test", "train/.venv/test"):
            self.assertFalse((self.app / path).exists())
        self.assertTrue(up.Installer(self.home).intact())
        self.sha = OLD
        up.Installer(self.home).prepare(offline=False)
        self.assertEqual(self.get.call_count, 1)
        self.run.assert_not_called()
        self.get.reset_mock()
        up.Installer(self.home).prepare(offline=True)
        self.get.assert_not_called()

    def test_portable_move_repairs_both_venvs_before_offline_launch(self):
        for name, version in ((".venv", "3.11.15"), (up.VIEWER, "3.13.9")):
            runtime = f"cpython-{version}-windows-x86_64-none"
            old = self.home / "old/.symarm/python" / runtime
            (self.app / name / "pyvenv.cfg").write_text(f"home = {old}\nuv = 0.12.0\n", encoding="utf8")
            new = self.home / "python" / runtime
            new.mkdir(parents=True)
            (new / "python.exe").touch()
        up.Installer(self.home).prepare(offline=True)
        self.get.assert_not_called()
        self.assertEqual([call.args[-1] for call in self.run.call_args_list],
                         [self.app / ".venv", self.app / up.VIEWER])
        for call in self.run.call_args_list:
            self.assertIn("--offline", call.args)
            self.assertIn("--allow-existing", call.args)
            self.assertTrue(call.args[-2].is_relative_to(self.home / "python"))
        self.assertEqual((self.app / up.CONFIG).read_bytes(), b"contents")

    def test_update_preserves_user_files_and_reuses_environments(self):
        keep = (up.CONFIG, "dataset/test", "output/test", "train/.venv/test", "collect/local.py")
        for name in keep:
            path = self.app / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"local")
        up.Installer(self.home).prepare(offline=False)
        for name in keep:
            self.assertEqual((self.app / name).read_bytes(), b"local")
        self.assertFalse((self.app / "collect/obsolete.py").exists())
        self.assertEqual((self.app / "collect/fresh.py").read_bytes(), b"fresh")
        self.assertEqual(self.run.call_count, 1)  # Only the final workbench probe.
        state = up.Installer(self.home)
        self.assertTrue(state.intact())
        self.assertEqual(state.revision, NEW)

    def test_lockfile_update_replaces_only_core_environment(self):
        self.entries["uv.lock"] = b"new"
        up.Installer(self.home).prepare(offline=False)
        self.assertEqual((self.app / ".venv" / up.PYTHON).read_text(), NEW)
        self.assertEqual((self.app / up.VIEWER / up.PYTHON).read_text(), OLD)
        sync = next(call.args for call in self.run.call_args_list if "sync" in call.args)
        self.assertIn("--locked", sync)
        self.assertIn("upload", sync)

    def test_broken_candidate_rolls_back_all_changes(self):
        self.entries["uv.lock"] = self.entries[up.REQUIREMENTS] = b"new"
        with patch.object(up, "probe", side_effect=subprocess.CalledProcessError(1, "probe")):
            updater = up.Installer(self.home)
            updater.prepare(offline=False)
            self.assertTrue(updater.warning)
        self.assertEqual(up.Installer(self.home).revision, OLD)
        self.assertTrue(up.Installer(self.home).intact())
        self.assertFalse((self.app / "collect/fresh.py").exists())
        for name in (".venv", up.VIEWER):
            self.assertEqual((self.app / name / up.PYTHON).read_text(), OLD)

    def test_recover_interruption_before_next_check(self):
        tx = up.Changes(self.home)
        name = "collect/ui/workbench.py"
        (tx.old / name).parent.mkdir(parents=True)
        (tx.new / name).parent.mkdir(parents=True)
        tx.plan.write_text(json.dumps([[name, True], ["docs/new.md", False]]))
        (self.app / name).replace(tx.old / name)
        (self.app / name).write_bytes(b"partial")
        (self.app / "docs").mkdir()
        (self.app / "docs/new.md").write_bytes(b"partial")
        (tx.new / "docs").mkdir()
        up.Installer(self.home).prepare(offline=True)
        self.assertEqual((self.app / name).read_bytes(), b"contents")
        self.assertFalse((self.app / "docs/new.md").exists())
        self.assertFalse(tx.pending.exists())

    def test_fresh_install_when_api_is_unavailable(self):
        extra = self.home / "other"
        extra.mkdir()
        data = BytesIO()
        with ZipFile(data, "w") as branch:
            branch.comment = NEW.encode()
            for name, content in self.entries.items():
                branch.writestr("ArmVLA-master/" + name, content)
        self.get.side_effect = [TimeoutError(), data.getvalue()]
        up.Installer(extra).prepare(offline=False)
        self.assertEqual(up.Installer(extra).revision, NEW)
        self.assertEqual(self.get.call_args.args[0], up.ARCHIVE + "refs/heads/master")

    def test_detect_damaged_file_and_repair_the_same_version(self):
        self.sha = OLD
        (self.app / "collect/ui/workbench.py").write_bytes(b"damaged")
        (self.app / up.CONFIG).write_bytes(b"my settings")
        up.Installer(self.home).prepare(offline=False)
        self.assertTrue(up.Installer(self.home).intact())
        self.assertEqual((self.app / up.CONFIG).read_bytes(), b"my settings")
        self.assertTrue(any("sync" in call.args for call in self.run.call_args_list))

    def test_corrupt_state_is_rebuilt_without_resetting_settings(self):
        (self.app / up.STATE).write_text("{")
        (self.app / up.CONFIG).write_bytes(b"local")
        up.Installer(self.home).prepare(offline=False)
        self.assertTrue(up.Installer(self.home).intact())
        self.assertEqual((self.app / up.CONFIG).read_bytes(), b"local")

    def test_install_failure_discards_uncommitted_download(self):
        self.entries["uv.lock"] = b"updated"
        self.run.side_effect = OSError("disk full")
        state = up.Installer(self.home)
        state.prepare(offline=False)
        self.assertTrue(state.warning)
        self.assertFalse(state.tx.pending.exists())
        self.assertTrue(state.intact())
        self.assertEqual(up.Installer(self.home).revision, OLD)

    def test_force_repair_refreshes_both_environments(self):
        self.sha = OLD
        up.Installer(self.home).prepare(offline=False, repair=True)
        self.assertEqual(sum("venv" in call.args for call in self.run.call_args_list), 2)

    def test_existing_unmanaged_file_cannot_be_overwritten(self):
        path = self.app / "collect/fresh.py"
        path.write_bytes(b"local")
        updater = up.Installer(self.home)
        updater.prepare(offline=False)
        self.assertEqual(updater.revision, OLD)
        self.assertTrue(updater.warning)
        self.assertEqual(path.read_bytes(), b"local")

    def test_invalid_new_python_version_is_not_passed_to_uv(self):
        self.entries[".python-version"] = b"../unexpected"
        updater = up.Installer(self.home)
        updater.prepare(offline=False)
        self.assertTrue(updater.warning)
        self.run.assert_not_called()
        self.assertEqual(up.Installer(self.home).revision, OLD)

    def test_network_failure_requires_a_complete_local_version(self):
        self.get.side_effect = TimeoutError()
        updater = up.Installer(self.home)
        updater.prepare(offline=False)
        self.assertTrue(updater.warning)
        (self.app / "collect/ui/workbench.py").unlink()
        with self.assertRaises(TimeoutError):
            up.Installer(self.home).prepare(offline=False)
        with self.assertRaises(RuntimeError):
            up.Installer(self.home).prepare(offline=True)

    def test_viewer_failure_does_not_block_workbench_and_is_retried(self):
        self.entries[up.REQUIREMENTS] = b"changed requirements"
        with patch.object(up, "probe_viewer", side_effect=OSError("test")):
            up.Installer(self.home).prepare(offline=False)
        state = up.Installer(self.home)
        self.assertEqual(state.revision, NEW)
        self.assertTrue(state.needs_viewer())
        state.prepare(offline=False)
        self.assertFalse(up.Installer(self.home).needs_viewer())

    def test_cancel_does_not_replace_existing_workbench(self):
        (self.home / "cancel").touch()
        with self.assertRaises(SystemExit):
            up.Installer(self.home).prepare(offline=False)
        self.assertEqual(up.Installer(self.home).revision, OLD)
        self.run.assert_not_called()

    def test_launch_uses_managed_python_and_existing_panel(self):
        state = up.Installer(self.home)
        with patch.object(subprocess, "Popen") as popen:
            popen.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(state.start(check=False), 0)
            self.assertEqual(popen.call_args.args[0], [self.app / ".venv" / up.PYTHON,
                                                      "-B", "-m", "collect.ui.workbench"])
            self.assertEqual(popen.call_args.kwargs["cwd"], self.app)
