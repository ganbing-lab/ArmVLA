"""Offline evaluation using short shared video shards and multiple segments per source."""
import csv
from hashlib import sha256
import json
import math
import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import Mock

from train.tests import test_viewer as fixtures

if fixtures.av:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from train.evaluation.data import Dataset, prepare
    from train.evaluation.metrics import score
    from train.evaluation.policies import header, parse, predict
    from train.observations import ACTION, STATE, VECTOR_COLUMNS


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def change(path, **changes):
    fixtures.write(path, {**read(path), **changes})


@unittest.skipUnless(fixtures.av, "Install train/viewer/requirements.txt to run evaluation tests")
class EvaluationTest(unittest.TestCase):
    def setUp(self):
        case = fixtures.ViewerTest()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.prepare()
        self.ds = case.ds
        self.home = self.ds.parent
        self.out = self.home / "result"
        self.plan_path = self.home / "split" / "plan.json"
        self.meta = self.ds / "meta/info.json"
        self.mapping = self.ds / "source_map.json"
        self.table = self.ds / "data/0/0.parquet"
        self.episodes = self.ds / "meta/episodes/0/0.parquet"
        self.task = "拧紧螺丝"
        self.layout = [("a", 2), ("a", 1), ("b", 4), ("test", 2)]
        self.make_dataset()

    def make_dataset(self):
        names = fixtures.DEFAULT_NAMES
        offset, counts = 0, Counter()
        episodes, records, tables = [], [], []
        self.truth = []
        for i, (source, n) in enumerate(self.layout):
            number = counts[source]
            counts[source] += 1
            task = self.task if source == "b" else "夹起螺丝刀"
            record = dict(episode_index=i, source="episode_" + source, segment=number, frames=n,
                          test_only=source == "test", task=task, outcome="unknown", config_sha256="a"*64,
                          grid_start=10.*number, grid_end=10.*number+(n-1)/20)
            records.append(record)
            ep = dict(episode_index=i, length=n, dataset_from_index=offset, dataset_to_index=offset+n,
                      **{"data/chunk_index": 0, "data/file_index": 0})
            for c in ("chest", "wrist"):
                key = f"videos/observation.images.{c}/"
                ep.update({key+"chunk_index": 0, key+"file_index": 0, key+"from_timestamp": offset/20,
                           key+"to_timestamp": (offset+n)/20})
            episodes.append(ep)
            rows = []
            for t in range(n):
                state = [i/2+t/8]*7
                row = dict(episode_index=i, index=offset+t, frame_index=t, task_index=int(task == self.task),
                           timestamp=t/20, action=[v+.25 for v in state])
                row[STATE] = state
                for signal in fixtures.UNITS:
                    row[VECTOR_COLUMNS[signal]] = [i+t]*7
                rows.append(row)
            table = pa.Table.from_pylist(rows)
            for key in VECTOR_COLUMNS.values():
                table = table.set_column(table.column_names.index(key), key, table[key].cast(pa.list_(pa.float32(), 7)))
            tables.append(table)
            self.truth.append([r["action"] for r in rows])
            offset += n
        self.tables = tables
        self.write_tables()
        fixtures.parquet(self.episodes, episodes)
        fixtures.parquet(self.ds / "meta/tasks.parquet", [dict(task="夹起螺丝刀", task_index=0),
                                                        dict(task=self.task, task_index=1)])
        for i, c in enumerate(("chest", "wrist")):
            fixtures.movie(self.ds / f"videos/observation.images.{c}/0.mp4", offset, i)
        change(self.meta, total_frames=offset, total_episodes=len(episodes), total_tasks=2, robot_type="single_arm_7d")
        change(self.mapping, episodes=records, total_frames=offset, robot_type="single_arm_7d", joint_names=names,
               shapes=dict(chest=[32, 32, 3], wrist=[32, 32, 3]))

    def write_tables(self):
        with pq.ParquetWriter(self.table, self.tables[0].schema) as writer:
            for table in self.tables:
                writer.write_table(table)

    def freeze(self):
        self.plan = prepare(self.ds, self.plan_path.parent, holdout=["episode_a"], horizon=3)
        return self.plan

    def rows(self, name="oracle", errors=None, latency=None):
        out = [header(self.plan, name=name, checkpoint="fixture", processor="identity", device="CPU",
                      training_sources=["episode_b"], latency_scope="predict")]
        for index in self.plan["evaluation_episodes"]:
            for t in range(len(self.truth[index])):
                block = np.full((3, 7), 100.)
                future = self.truth[index][t:t+3]
                block[:len(future)] = future
                if errors is not None:
                    block[:len(future)] += errors
                row = dict(episode_index=index, frame_index=t, actions=block.tolist())
                if latency is not None:
                    row["latency_ms"] = latency[len(out)-1]
                out.append(row)
        return out

    def save(self, rows, name="model.jsonl"):
        path = self.home / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf8")
        return path

    def compare(self, *files, **options):
        return score(self.ds, self.plan_path, self.out, predictions=files, **options)

    def test_group_split_is_stable_disjoint_and_reusable(self):
        data = Dataset(self.ds)
        random = data.split(seed=42)
        self.assertEqual(random, data.split(seed=42))
        self.assertEqual(random["excluded_sources"], ["episode_test"])
        self.assertEqual(0 in random["training_episodes"], 1 in random["training_episodes"])
        self.assertFalse(set(random["training_sources"]) & set(random["evaluation_sources"]))
        plan = self.freeze()
        self.assertEqual(plan["training_episodes"], [2])
        self.assertEqual(plan["evaluation_episodes"], [0, 1])
        self.assertEqual(plan["evaluation_frames"], 3)
        self.assertEqual(plan, read(self.plan_path))
        rows = [parse(s) for s in self.plan_path.with_name("observations.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1]["images"]["observation.images.chest"]["frame"], 2)
        self.assertEqual(set(rows[0]["observation"]), set(plan["observation_keys"]))
        self.assertNotIn(ACTION, str(rows))

    def test_task_filter_and_test_mode(self):
        data = Dataset(self.ds)
        test = data.split(test_only=True)
        self.assertEqual(test["evaluation_episodes"], [3])
        self.assertEqual(test["training_sources"], [])
        one = data.split(holdout=["episode_b"], tasks=[self.task])
        self.assertEqual(one["evaluation_sources"], ["episode_b"])
        self.assertEqual(one["training_episodes"], [])
        for options in (dict(tasks=[self.task]), dict(tasks=["missing"]), dict(holdout=["episode_test"]),
                        dict(holdout=["episode_a"]*2), dict(test_only=True, fraction=.2),
                        dict(horizon=0), dict(horizon=True), dict(fraction=float("nan")), dict(fraction=1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                data.split(**options)

    def test_only_test_never_auto_promoted(self):
        self.layout = [("test", 3)]
        self.make_dataset()
        with self.assertRaisesRegex(ValueError, "没有正式"):
            prepare(self.ds, self.out)
        self.assertFalse(self.out.exists())
        plan = prepare(self.ds, self.out, test_only=True)
        self.assertEqual(plan["mode"], "test_only")

    def test_exact_errors_weights_latency_and_padding(self):
        self.freeze()
        perfect = self.save(self.rows(), "perfect.jsonl")
        errors = self.save(self.rows("偏差", [1]*6+[2], [1, 50, 100]))
        report = self.compare(perfect, errors)
        self.assertEqual(report, read(self.out / "report.json"))
        best, shifted = report["models"]
        self.assertEqual(best["predictions_sha256"], sha256(perfect.read_bytes()).hexdigest())
        self.assertEqual(best["overall"]["peak_rad"], 0)
        self.assertEqual(best["overall"]["actions"], 4)
        self.assertIsNone(best["latency"])
        self.assertEqual(best["masked"], 5)
        self.assertEqual([s["actions"] for s in best["steps"]], [3, 1, 0])
        self.assertIsNone(best["steps"][-1]["mae_rad"])
        self.assertAlmostEqual(shifted["overall"]["mae_rad"], 8/7)
        self.assertAlmostEqual(shifted["overall"]["rmse_rad"], math.sqrt(10/7))
        self.assertEqual(shifted["overall"]["gripper_mae_rad"], 2)
        self.assertEqual(shifted["overall"]["arm_mae_rad"], 1)
        self.assertEqual(shifted["joints"][-1]["peak_rad"], 2)
        self.assertEqual(shifted["tasks"]["夹起螺丝刀"]["actions"], 4)
        self.assertAlmostEqual(shifted["source_macro_mae_rad"], 8/7)
        self.assertEqual(shifted["latency"]["over_budget"], 1)
        self.assertEqual(shifted["latency"]["p50_ms"], 50)
        self.assertAlmostEqual(shifted["latency"]["p95_ms"], 95)
        self.assertIn("偏差", (self.out / "report.md").read_text(encoding="utf8"))
        with (self.out / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[1]["valid_steps"], "1")
        self.assertEqual(float(rows[2]["target_j1"]), .75)

    def test_causal_baselines_and_reset_at_segment_boundary(self):
        self.freeze()
        report = self.compare(baselines=["hold", "trend"])
        hold, trend = report["models"]
        self.assertEqual(hold["steps"][0]["mae_rad"], .25)
        self.assertEqual(hold["steps"][1]["mae_rad"], .375)
        self.assertEqual(trend["steps"][0]["mae_rad"], (.25+.125+.25)/3)
        rows = [parse(x) for x in (self.out / "trend.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual(rows[-1]["actions"], [[.5]*7]*3)

    def test_vision_adapter_only_sees_current_inputs(self):
        self.freeze()
        reset, colors = [], []
        sync = Mock()

        def factory():
            reset.append(0)

            def policy(sample):
                self.assertNotIn(ACTION, sample)
                self.assertNotIn("outcome", sample)
                self.assertEqual(reset[-1], sample["frame_index"])
                reset[-1] += 1
                rgb = sample["observation.images.chest"]
                colors.append(float(rgb[0, 0, 0]))
                self.assertEqual(rgb.shape, (32, 32, 3))
                self.assertEqual(rgb.dtype, np.uint8)
                self.assertIn("observation.images.wrist", sample)
                sample[STATE][:] = 0
                return np.tile(sample[STATE], (3, 1))

            return policy

        path = predict(self.ds, self.plan_path, self.home / "adapter", factory, name="视觉",
                       checkpoint="v1", processor="identity", device="CPU", training_sources=[],
                       synchronize=sync)
        self.assertEqual(reset, [2, 1])
        self.assertEqual(sync.call_count, 6)
        np.testing.assert_allclose(colors, [80, 95, 110], atol=6)
        scores, = self.compare(path)["models"]
        self.assertEqual(scores["overall"]["peak_rad"], .75)

    def test_reject_invalid_or_misaligned_predictions_atomically(self):
        self.freeze()
        good = self.rows()
        bad = [good[:-1], good+[good[-1]], [good[0], good[2], good[1], good[3]], [*good[:2], *good[1:]]]
        for key, value in (("plan_id", "different"), ("training_sources", ["episode_a"]),
                           ("training_sources", ["episode_test"]), ("joint_names", ["j1"]*7),
                           ("action", "delta"), ("processor", ""), ("device", None)):
            rows = deepcopy(good)
            rows[0][key] = value
            bad.append(rows)
        for key, value in (("actions", [[0]*7]), ("actions", [[0]*8]*3), ("actions", [[True]*7]*3),
                           ("actions", [[1.]*7]*2 + [[float("nan")]*7]), ("frame_index", False),
                           ("episode_index", 1), ("latency_ms", -1), ("latency_ms", 2)):
            rows = deepcopy(good)
            rows[1][key] = value
            bad.append(rows)
        for i, rows in enumerate(bad):
            with self.subTest(index=i), self.assertRaises(ValueError):
                self.compare(self.save(rows), baselines=["hold"])
            self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "重复"):
            parse('{"actions": [], "actions": []}')

    def test_dataset_content_and_split_bound_to_plan(self):
        plan = self.freeze()
        change(self.plan_path, evaluation_episodes=[1])
        with self.assertRaisesRegex(ValueError, "计划"):
            self.compare(baselines=["hold"])
        fixtures.write(self.plan_path, plan)
        video = self.ds / "videos/observation.images.chest/0.mp4"
        fixtures.movie(video, 9, 2)
        with self.assertRaisesRegex(ValueError, "计划"):
            self.compare(baselines=["hold"])
        self.assertFalse(self.out.exists())

    def test_check_for_hiding_test_or_duplicate_recordings(self):
        src = read(self.mapping)
        for field, value in (("segment", 0), ("test_only", 0), ("test_only", True),
                             ("task", "other"), ("grid_start", 0.), ("config_sha256", "b"*64)):
            broken = deepcopy(src)
            broken["episodes"][1][field] = value
            fixtures.write(self.mapping, broken)
            with self.subTest(field=field), self.assertRaises(ValueError):
                Dataset(self.ds)
        for record in src["episodes"]:
            record["recording_id"] = "a"*32
        fixtures.write(self.mapping, src)
        with self.assertRaisesRegex(ValueError, "复用"):
            Dataset(self.ds)

    def test_bad_table_in_training_split_stops_publication(self):
        original = self.tables[2]
        for field, value in (("index", 10), ("episode_index", 0), ("frame_index", 8),
                             ("timestamp", 1.), ("task_index", 0), (ACTION, [float("inf")]*7)):
            col = original.schema.field(field)
            self.tables[2] = original.set_column(original.column_names.index(field), field,
                                                  pa.array([value]*4, type=col.type))
            self.write_tables()
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.freeze()
            self.assertFalse(self.plan_path.parent.exists())

    def test_missing_optional_telemetry_is_supported(self):
        self.tables = [t.select([k for k in t.column_names if not k.startswith("observation.") or k == STATE])
                       for t in self.tables]
        self.write_tables()
        features = read(self.meta)["features"]
        for k in fixtures.UNITS:
            features.pop(VECTOR_COLUMNS[k])
        change(self.meta, features=features)
        change(self.mapping, telemetry_units={})
        plan = self.freeze()
        self.assertEqual(plan["observation_keys"], [STATE])
        result = self.compare(baselines=["hold"])
        self.assertEqual(result["models"][0]["frames"], 3)

    def test_model_failure_does_not_publish_partial_predictions(self):
        self.freeze()
        with self.assertRaisesRegex(ValueError, "有限"):
            predict(self.ds, self.plan_path, self.out, lambda: lambda x: np.full((3, 7), np.inf),
                    name="faulty", checkpoint="v1", processor="identity", device="CPU",
                    training_sources=[], images=False)
        self.assertFalse(self.out.exists())

    def test_protect_inputs_and_comparison_identity(self):
        with self.assertRaises(ValueError):
            prepare(self.ds, self.ds / "results")
        self.freeze()
        with self.assertRaises(FileExistsError):
            self.freeze()
        with self.assertRaises(ValueError):
            self.compare()
        with self.assertRaises(ValueError):
            self.compare(baselines=["hold"], budget_ms=float("inf"))
        path = self.save(self.rows())
        with self.assertRaisesRegex(ValueError, "名称重复"):
            self.compare(path, path)
        self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            score(self.ds, self.plan_path, self.plan_path.parent/"nested", predictions=[path])
        self.compare(path)
        with self.assertRaises(FileExistsError):
            self.compare(path)

    def test_macro_average_weights_sources_not_frames(self):
        self.plan = prepare(self.ds, self.plan_path.parent, holdout=["episode_a", "episode_b"], horizon=3)
        rows = self.rows()
        rows[0]["training_sources"] = []
        for record in rows[1:]:
            if record["episode_index"] == 2:
                record["actions"] = (np.asarray(record["actions"])+1).tolist()
        result, = self.compare(self.save(rows))["models"]
        self.assertEqual(result["source_macro_mae_rad"], .5)
        self.assertAlmostEqual(result["overall"]["mae_rad"], 9/13)
        self.assertEqual(result["tasks"][self.task]["actions"], 9)

    def test_report_text_is_inert(self):
        self.freeze()
        path = self.save(self.rows(name="=a|<b>"))
        self.compare(path)
        md = (self.out / "report.md").read_text(encoding="utf8")
        self.assertNotIn("<b>", md)
        self.assertIn(r"=a\|&lt;b&gt;", md)
        with (self.out / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(next(csv.DictReader(f))["policy"], "'=a|<b>")

    def test_workbench_training_stats_export(self):
        from unittest.mock import patch
        from train.evaluation.training import main

        plan = prepare(self.ds, self.plan_path.parent, holdout=["episode_b"])
        args = ["training", "--dataset", str(self.ds), "--plan", str(self.plan_path), "--output", str(self.out)]
        with patch("sys.argv", args):
            main()
            with self.assertRaises(FileExistsError):
                main()
        saved = read(self.out / "stats.json")
        self.assertEqual(saved["plan_id"], plan["plan_id"])
        self.assertEqual(saved["training_sources"], ["episode_a"])
        self.assertEqual(saved["stats"][ACTION]["count"], 3)

    def test_training_moments_ignore_holdout_and_test_only(self):
        from train.evaluation.training import open_training_split, vector_stats

        data = Dataset(self.ds)
        plan = data.split(holdout=["episode_b"])
        stats = vector_stats(data, plan)
        self.assertEqual(stats[STATE]["count"], 3)
        self.assertAlmostEqual(stats[STATE]["mean"][0], (0+.125+.5)/3)
        self.assertAlmostEqual(stats[ACTION]["std"][0], np.std([.25, .375, .75]))
        self.assertEqual(set(stats), set(VECTOR_COLUMNS.values()))
        with self.assertRaisesRegex(ValueError, "计划"):
            vector_stats(data, dict(plan, training_episodes=[0, 1, 3]))
        prepare(self.ds, self.plan_path.parent, test_only=True)
        with self.assertRaisesRegex(ValueError, "没有可训练"):
            open_training_split(self.ds, self.plan_path)


class TrainingIntegrationTest(unittest.TestCase):
    def test_official_dataset_training_filter_and_action_windows(self):
        from train.tests import test_conversion as conv
        if not conv.HAS_DATASET:
            self.skipTest("Install train dependencies for LeRobot integration")
        from train.evaluation.training import open_training_split
        from train.observations import pack_observation

        case = conv.TestConversion()
        self.addCleanup(case.doCleanups)
        case.setUp()
        conv.fixture(case.raw, "episode_002", offset=1., missing=(10,))
        check = conv.fixture(case.raw, "episode_test", offset=2.)
        change(check / "meta.json", test_only=True)
        conv.convert(case.raw, case.output, cpu=True)
        folder = case.raw.parent / "split"
        plan = prepare(case.output, folder, holdout=["episode_001"], horizon=3)
        self.assertEqual(plan["training_sources"], ["episode_002"])
        self.assertEqual(plan["training_episodes"], [1, 2])
        self.assertEqual(plan["evaluation_episodes"], [0])
        subset, stats = open_training_split(case.output, folder / "plan.json")
        self.assertEqual(len(subset), 22)
        self.assertEqual(stats[STATE]["count"], 22)
        self.assertGreater(stats[STATE]["mean"][0], 1.)
        self.assertLess(stats[STATE]["mean"][0], 1.23)
        first = subset[0]
        self.assertEqual(tuple(first[ACTION].shape), (3, 7))
        self.assertEqual(int(first["episode_index"]), 1)
        self.assertEqual(first["action_is_pad"].tolist(), [False, False, False])
        self.assertEqual(tuple(pack_observation(first, stats=stats).shape), (28,))
        last = subset[len(subset)-1]
        self.assertEqual(int(last["episode_index"]), 2)
        self.assertEqual(last["action_is_pad"].tolist(), [False, True, True])
        result = score(case.output, folder / "plan.json", case.raw.parent / "score", baselines=["hold"])
        self.assertEqual(result["models"][0]["frames"], 23)
        self.assertAlmostEqual(result["models"][0]["steps"][0]["mae_rad"], .31, places=5)
