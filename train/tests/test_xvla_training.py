"""CPU tests for the portable archive, action windows, checkpoint selection and metrics."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path, PurePosixPath, PureWindowsPath
import tarfile
import tempfile
import unittest
from unittest.mock import Mock

from train.xvla.pack import pack

HAS_DATASET = find_spec("lerobot") is not None
if HAS_DATASET:
    import torch
    from train.convert.raw import read_json
    from train.convert.to_lerobot import convert
    from train.evaluation.data import Dataset
    from train.evaluation.metrics import score
    from train.tests.test_conversion import fixture, save
    from train.xvla.fit import arguments, checkpoint_dir, plot_loss, replay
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
                for module in ("train/observations", "collect/telemetry", "collect/services/session",
                               "train/evaluation/policies", "train/evaluation/data", "train/viewer/data"):
                    self.assertIn(f"Arm-XVLA/{module}.py", names)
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
        records = [dict(source=s, episode_index=i, frames=n, test_only=False)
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

    def test_test_only_clips_never_shift_the_holdout_or_training_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, ds = root / "raw", root / "export"
            for i in (0, 2, 4):
                path = fixture(raw, f"episode_{i}", samples=12, offset=2) / "meta.json"
                save(path, dict(read_json(path), test_only=True, telemetry_source="simulated"))
            fixture(raw, "episode_1", samples=36)
            fixture(raw, "episode_3", samples=32, offset=1)
            mapping = convert(raw, ds, cpu=True, telemetry=["current"])
            cameras = ["chest", "wrist"]
            data = Windows(ds, cameras, 30, None)
            self.assertEqual(data.train, list(range(10, 15)))
            self.assertEqual(data.valid, [54])
            self.assertEqual(data.plan["training_sources"], ["episode_1"])
            self.assertEqual(data.plan["evaluation_sources"], ["episode_3"])
            self.assertEqual(data.plan["excluded_sources"], ["episode_0", "episode_2", "episode_4"])
            self.assertLess(max(data.meta["action"]["mean"]), .6)
            self.assertLess(max(data.meta["state"]["mean"]), .3)
            plan = data.dataset.split(holdout=["episode_1"], horizon=16)
            other = Windows(ds, cameras, 30, None, plan=plan)
            self.assertEqual(other.train, [54])
            self.assertEqual(other.valid, data.train)
            self.assertGreater(min(other.meta["action"]["mean"]), 1)
            self.assertEqual(other.meta["plan_id"], plan["plan_id"])
            for invalid in (dict(plan, training_sources=["episode_0"]), data.dataset.split(test_only=True),
                            data.dataset.split(horizon=31), data.dataset.split(holdout=["episode_1", "episode_3"])):
                with self.subTest(plan=invalid), self.assertRaises(ValueError):
                    Windows(ds, cameras, 30, None, plan=invalid)
            for row in mapping["episodes"]:
                row["test_only"] = True
            save(ds / "source_map.json", mapping)
            with self.assertRaisesRegex(ValueError, "没有正式录制"):
                Windows(ds, cameras, 30, 0)
            del mapping["episodes"][0]["test_only"]
            save(ds / "source_map.json", mapping)
            with self.assertRaisesRegex(ValueError, "test_only"):
                Windows(ds, cameras, 30, 0)
            del mapping["telemetry_units"]
            save(ds / "source_map.json", mapping)
            with self.assertRaisesRegex(ValueError, "遥测单位"):
                Windows(ds, cameras, 30, 0)

    def test_frozen_plan_replay_matches_training_inputs_and_scores_short_clips(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw, ds, out = root / "raw", root / "export", root / "predictions"
            fixture(raw, "episode_a", "move", missing=(10,))
            fixture(raw, "episode_b", "move", samples=36, offset=1)
            fixture(raw, "episode_c", "excluded", offset=2)
            convert(raw, ds, cpu=True, telemetry=["load", "velocity"])
            plan = Dataset(ds).split(tasks=["move"], holdout=["episode_a"], horizon=16)
            data = Windows(ds, ["chest", "wrist"], 30, None, plan=plan)
            self.assertEqual(data.train, list(range(22, 27)))
            self.assertFalse(data.valid)
            layout = {"image": "observation.images.chest", "image2": "observation.images.wrist"}
            first = data.inputs([data.reader.get_item(0)], layout, lambda batch: batch)
            policy = torch.nn.Linear(1, 1)
            policy.reset = Mock()
            policy.predict_action_chunk = Mock(return_value=torch.zeros(1, 30, 7))
            check = root / "checkpoint"
            check.mkdir()
            (check / "recipe.json").write_text("{}")
            (check / "adapter.safetensors").write_bytes(b"test")
            replay(policy, lambda batch: batch, layout, data, check, out)
            self.assertEqual(policy.reset.call_count, 2)
            self.assertEqual(policy.predict_action_chunk.call_count, 22)
            batch = policy.predict_action_chunk.call_args_list[0].args[0]
            self.assertEqual(set(batch), {"task", "observation.state", "image", "image2"})
            for key in ("image", "image2", "observation.state"):
                torch.testing.assert_close(batch[key], first[key])
            self.assertEqual(batch["task"], ["move"])
            self.assertEqual(read_json(out / "plan.json"), plan)
            path = out / "predictions.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
            self.assertEqual(rows[0]["training_sources"], ["episode_b"])
            self.assertEqual(rows[1]["actions"], [data.meta["action"]["mean"]] * 16)
            result = score(ds, out / "plan.json", root / "score", predictions=[path])
            model, = result["models"]
            self.assertEqual(model["overall"]["actions"], 55 + 78)
            self.assertEqual(model["masked"], 22 * 16 - 133)
            policy.predict_action_chunk.return_value = torch.zeros(1, 30, 20)
            with self.assertRaisesRegex(ValueError, "七维动作块"):
                replay(policy, lambda batch: batch, layout, data, check, root / "bad")
            self.assertFalse((root / "bad").exists())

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
            for args in (["train", "--plan", "p", "--holdout", "0"], ["check", "--predictions", "x"],
                         ["resume", "--plan", "p"], ["evaluate", "--holdout", "1"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    arguments(args)
