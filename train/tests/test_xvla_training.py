"""CPU tests for the portable archive, action windows, checkpoint selection and metrics."""
import io
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path, PurePosixPath, PureWindowsPath
import tarfile
import tempfile
import unittest

from train.xvla.pack import pack

HAS_DATASET = find_spec("lerobot") is not None
if HAS_DATASET:
    import torch
    from train.convert.to_lerobot import convert
    from train.tests.test_conversion import fixture
    from train.xvla.fit import arguments, checkpoint_dir, plot_loss
    from train.xvla.windows import Windows, fingerprint, normalize, split_windows


class TestPackaging(unittest.TestCase):
    def test_allowlist_lf_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            path = Path(temp) / "bundle.tar"
            pack(path)
            with tarfile.open(path) as tar:
                names = tar.getnames()
                self.assertTrue(all(n.startswith("Arm-XVLA/") for n in names))
                self.assertFalse(any(".venv" in n or ".git" in n or "dataset/" in n for n in names))
                for script in ("setup", "train", "resume", "evaluate", "run"):
                    member = tar.getmember(f"Arm-XVLA/train/xvla/{script}.sh")
                    self.assertNotIn(b"\r", tar.extractfile(member).read())
                    self.assertTrue(member.mode & 0o100)
            with self.assertRaises(FileExistsError):
                pack(path)
            failed = Path(temp) / "broken.tar"
            with self.assertRaises(ValueError):
                pack(failed, assets=Path(temp))
            self.assertFalse(failed.exists())


@unittest.skipUnless(HAS_DATASET, "requires isolated train environment")
class TestTraining(unittest.TestCase):
    def test_cross_platform_camera_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            names = ["videos/chest/0.mp4", "videos/Wrist/0.mp4"]
            for name in names:
                (root / name).parent.mkdir(parents=True)
                (root / name).write_bytes(name.encode())
            linux = fingerprint(root, list(map(PurePosixPath, names)))
            windows = fingerprint(root, list(map(PureWindowsPath, names)))
            self.assertEqual(linux, windows)
            self.assertEqual(windows, fingerprint(root, names))
            (root / names[0]).write_bytes(b"changed")
            self.assertNotEqual(linux, fingerprint(root, names))

    def test_source_grouping_and_final_window(self):
        records = [dict(source=s, episode_index=i, frames=n)
                   for i, (s, n) in enumerate([("A", 4), ("B", 5), ("A", 3)])]
        train, valid, frames, held = split_windows(records, 3, None)
        self.assertEqual(held, ["B"])
        self.assertEqual(train, [0, 1, 9])
        self.assertEqual(valid, [4, 5, 6])
        self.assertEqual(frames, [0, 1, 2, 3, 9, 10, 11])
        self.assertEqual(split_windows(records[:1], 3, None)[1], [])
        with self.assertRaises(ValueError):
            split_windows(records, 4, 0)
        with self.assertRaises(ValueError):
            split_windows(records, 2, 2)

    def test_archive_roundtrip_training_stats_and_targets(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            fixture(root / "raw")
            fixture(root / "raw", "episode_002", "移开", offset=1)
            ds = root / "export"
            convert(root / "raw", ds, cpu=True)
            (ds / "password.txt").write_text("unrelated")
            pack(root / "bundle.tar", ds)
            with tarfile.open(root / "bundle.tar") as tar:
                self.assertFalse(any(n.endswith("password.txt") for n in tar.getnames()))
                tar.extractall(root / "extracted", filter="data")
            data = Windows(root / "extracted/Arm-XVLA/dataset/lerobot", ["chest", "wrist"], 5, None)
            self.assertEqual(data.meta["holdout_sources"], ["episode_002"])
            self.assertLess(max(data.meta["action"]["mean"]), 0.6)
            layout = {"observation.images.image": "observation.images.chest"}
            obs, targets = data.batch([0, data.train[-1]], layout, lambda x: x)
            self.assertNotIn("action", obs)
            self.assertEqual(tuple(targets.shape), (2, 5, 7))
            self.assertTrue(torch.equal(targets[0], data.actions[:5]))
            self.assertTrue((targets[-1] < 1).all())
            norm = data.meta["action"]
            self.assertTrue(torch.allclose(normalize(normalize(targets, norm), norm, True), targets))

    def test_latest_and_loss_plot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(ValueError):
                checkpoint_dir(root / "last")
            for name in ("step-2", ".saving-10", "step-11"):
                (root / name).mkdir()
            self.assertEqual(checkpoint_dir(root / "last"), root.resolve() / "step-11")
            (root / "loss-from-0.csv").write_text("step,loss,grad_norm,peak_mib\n1,0.1,1,42\n2,8,1,42\n")
            (root / "loss-from-1.csv").write_text("step,loss,grad_norm,peak_mib\n2,0.2,1,42\n")
            plot_loss(root, 2)
            self.assertIn("max 0.20000", (root / "loss.svg").read_text())

    def test_bad_hyperparameters(self):
        with redirect_stderr(io.StringIO()):
            for option in ("--batch-size", "--save-every", "--steps", "--lr"):
                with self.assertRaises(SystemExit):
                    arguments(["train", option, "0"])
            with self.assertRaises(SystemExit):
                arguments(["train", "--checkpoint", "bad"])
