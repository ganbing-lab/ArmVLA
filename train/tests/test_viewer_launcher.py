"""Check the standalone viewer launcher without installing GUI or video dependencies."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from train.viewer import app


class LauncherTest(unittest.TestCase):
    def test_direct_run(self):
        root = Path(__file__).resolve().parents[2]
        env = root / "train/viewer/.venv"
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        with patch.object(Path, "is_file", return_value=True), patch.object(app.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(app.main([]), 0)
            run.assert_called_once_with(
                [str(python), "-m", "train.viewer", "--auto", "--raw", "dataset/raw"], cwd=root)

    def test_forward_options_and_exit_status(self):
        with patch.object(Path, "is_file", return_value=True), patch.object(app.subprocess, "run") as run:
            run.return_value.returncode = 2
            options = ["--port", "8766", "--no-open"]
            self.assertEqual(app.main(options), 2)
            self.assertEqual(run.call_args.args[0][-len(options):], options)

    def test_missing_environment(self):
        with patch.object(Path, "is_file", return_value=False), patch.object(app.subprocess, "run") as run:
            with self.assertRaisesRegex(SystemExit, "docs/dataset_viewer.md"):
                app.main([])
            run.assert_not_called()
