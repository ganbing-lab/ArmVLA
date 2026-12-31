"""Exercise offline inputs and benchmark accounting without downloading weights."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

HAS_DATASET = find_spec("lerobot") is not None
if HAS_DATASET:
    import torch
    from lerobot.configs import NormalizationMode

    from train.tests.test_conversion import fixture, save
    from train.convert.raw import read_json
    from train.convert.to_lerobot import convert
    from train.xvla.benchmark import measure, save_report
    from train.xvla.inputs import input_layout, observation, open_export


class TestArguments(unittest.TestCase):
    def test_invalid_ranges_and_paths(self):
        from train.xvla.__main__ import arguments

        with tempfile.TemporaryDirectory() as temp, redirect_stderr(io.StringIO()):
            root = Path(temp)
            base = ["--dataset", str(root / "data"), "--output", str(root / "new")]
            for opt in (["--warmup", "-1"], ["--iterations", "0"], ["--start", "-1"],
                        ["--denoising-steps", "0"],
                        ["--output", str(root)], ["--output", str(root / "data/out")]):
                with self.subTest(opt=opt), self.assertRaises(SystemExit):
                    arguments(base + opt)
            self.assertEqual(arguments(base + ["--device", "cpu"]).dtype, "float32")
            self.assertIsNone(arguments(base).denoising_steps)
            self.assertEqual(arguments(base + ["--denoising-steps", "3"]).denoising_steps, 3)


@unittest.skipUnless(HAS_DATASET, "requires isolated train environment")
class TestXVLA(unittest.TestCase):
    def setUp(self):
        self.cameras = ["chest", "wrist"]
        self.config = SimpleNamespace(
            image_features=["observation.images.image", "observation.images.image2",
                            "observation.images.image3"],
            max_state_dim=20, use_proprio=True,
            normalization_mapping={"STATE": NormalizationMode.IDENTITY},
            chunk_size=2, action_feature=SimpleNamespace(shape=(20,)))
        self.layout = input_layout(self.config, self.cameras, False)

    def test_real_export_and_simulation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "raw")
            fixture(root / "raw", "episode_002", "放回盒中", offset=1)
            convert(root / "raw", root / "export", cpu=True)
            with self.assertRaisesRegex(ValueError, "RGB"):
                open_export(root / "export", ["chest", "missing"])
            reader, _ = open_export(root / "export", self.cameras)
            sample = reader.get_item(len(reader)-1)
            single = observation(sample, self.layout, False)
            self.assertEqual(set(single), {"observation.state", "task", *self.layout})
            self.assertEqual(single["task"], "放回盒中")
            self.assertEqual(single["observation.state"].shape, (7,))
            self.assertNotIn("action", single)
            layout = input_layout(self.config, self.cameras, True)
            dual = observation(sample, layout, True)
            self.assertEqual(dual["observation.state"].shape, (14,))
            self.assertTrue(torch.equal(dual["observation.images.image3"], sample["observation.images.wrist"]))
            self.assertTrue(torch.equal(dual["observation.images.image"], sample["observation.images.chest"]))

    def test_position_only_legacy_and_inconsistent_telemetry(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fixture(root / "raw")
            ds = root / "export"
            mapping = convert(root / "raw", ds, cpu=True, telemetry=[])
            self.assertEqual(len(open_export(ds, self.cameras)[0]), 23)
            # Accept pre-telemetry exports for benchmarking, without weakening modern manifests.
            del mapping["telemetry_units"]
            save(ds / "source_map.json", mapping)
            with self.assertRaisesRegex(ValueError, "遥测单位"):
                open_export(ds, self.cameras)
            del mapping["episodes"][0]["test_only"]
            save(ds / "legacy.json", mapping)
            (ds / "source_map.json").unlink()
            reader, _ = open_export(ds, self.cameras)
            self.assertEqual(tuple(reader.get_item(0)["observation.state"].shape), (7,))
            stats = ds / "meta/stats.json"
            save(stats, {**read_json(stats), "observation.current": {}})
            with self.assertRaisesRegex(ValueError, "导出特征"):
                open_export(ds, self.cameras)

    def test_reject_truncation_and_bad_input(self):
        self.config.max_state_dim = 7
        with self.assertRaisesRegex(ValueError, "截断"):
            input_layout(self.config, self.cameras, True)
        self.config.normalization_mapping["STATE"] = NormalizationMode.MEAN_STD
        with self.assertRaisesRegex(ValueError, "IDENTITY"):
            input_layout(self.config, self.cameras, False)
        for state in (torch.zeros(8), torch.full((7,), float("nan"))):
            with self.assertRaisesRegex(ValueError, "关节状态"):
                observation({"observation.state": state}, self.layout, False)
        with self.assertRaisesRegex(ValueError, "语言"):
            observation({"observation.state": torch.zeros(7), "task": " "}, self.layout, False)

    def benchmark(self, result):
        reader = Mock()
        reader.get_item.side_effect = lambda i: {
            "index": i, "episode_index": 0, "frame_index": i, "task": "抓取",
            "observation.state": torch.zeros(7), **{k: torch.zeros(3, 2, 2) for k in self.layout.values()}}
        policy = Mock(config=self.config)
        policy.predict_action_chunk.return_value = result
        stream, sync = io.StringIO(), Mock()
        with patch("train.xvla.benchmark.perf_counter", side_effect=[0,1,9,10, 11,12,13,15, 16,17,19,21]):
            times = measure(reader, lambda batch: batch, policy, self.layout, False, start=4, warmup=1,
                            iterations=2, stream=stream, synchronize=sync)
        self.assertEqual(sync.call_count, 6)
        self.assertEqual(policy.predict_action_chunk.call_count, 3)
        return times, [json.loads(line) for line in stream.getvalue().splitlines()]

    def test_whole_chunk_timing_and_report(self):
        times, rows = self.benchmark(torch.ones(1, 2, 20))
        self.assertEqual(times, ([1000, 2000], [4000, 5000]))
        self.assertEqual([row["index"] for row in rows], [4, 5])
        self.assertEqual(rows[0]["raw_chunk"], [[1.0]*20]*2)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            output = Path(temp)
            save_report(output, {}, *times)
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["model_ms"]["p95"], 1950)
            self.assertTrue((output / "latency.svg").is_file())

    def test_reject_invalid_model_output_during_warmup(self):
        for bad in (torch.ones(1, 2, 7), torch.full((1, 2, 20), float("inf"))):
            with self.assertRaisesRegex(ValueError, "第 4 帧"):
                self.benchmark(bad)
