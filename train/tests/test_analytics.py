"""Checks use disposable RAW and paired LeRobot fixtures, never the operator's data."""
import csv
import json
import shutil
import unittest
from unittest.mock import patch

from train.tests import test_viewer as fixtures

if fixtures.av:
    from train.analytics.__main__ import build
    from train.analytics.metrics import analyze


def update(path, **fields):
    doc = json.loads(path.read_text(encoding="utf8"))
    fixtures.write(path, {**doc, **fields})


@unittest.skipUnless(fixtures.av, "Install train/viewer/requirements.txt to test analytics")
class AnalyticsTest(unittest.TestCase):
    def setUp(self):
        case = fixtures.ViewerTest()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.prepare()
        self.case = case
        self.raw, self.ds, self.labels, self.ep = case.raw, case.ds, case.labels, case.ep
        self.meta = self.ep / "meta.json"
        self.output = self.raw.parent / "report"

    def duplicate(self, number, **fields):
        folder = self.raw / f"episode_{number:03}"
        shutil.copytree(self.ep, folder)
        update(folder / "meta.json", episode_id=folder.name, **fields)
        return folder

    def test_metrics_grid_and_full_readback(self):
        report = analyze(self.raw, dataset=self.ds, full_video=True)
        self.assertEqual(report["paired"], dict(segments=1, frames=7, sources=1, issues=[], unmapped=[]))
        cohort = report["candidate"]
        self.assertEqual(cohort["rates"]["20"], dict(frames=7, segments=1, empty=0))
        self.assertIsNone(cohort["success_rate"])
        self.assertAlmostEqual(cohort["seconds"], .4)
        row, = report["items"]
        self.assertEqual(row["samples"], 9)
        self.assertAlmostEqual(row["feedback_lag_p95_ms"], 1)
        joint = row["joints"][-1]
        self.assertAlmostEqual(joint["tracking_mae_rad"], .5)
        self.assertAlmostEqual(joint["max_step_rad"], .01)
        self.assertAlmostEqual(joint["travel_rad"], .08)
        self.assertAlmostEqual(joint["peak_abs_current_ma"], 9.6)
        self.assertEqual(len(joint["trace_rad"]), 32)
        self.assertEqual(joint["trace_rad"][-1], .08)
        self.assertAlmostEqual(row["streams"]["chest"]["mean_hz"], 20)

    def test_reject_bad_media_without_discarding_other_sources(self):
        self.duplicate(2)
        (self.ep / "wrist.mp4").write_bytes(b"broken")
        (self.raw / "episode_003").mkdir()
        report = analyze(self.raw)
        self.assertEqual(report["invalid"], 2)
        self.assertEqual(report["candidate"]["sources"], 1)
        self.assertTrue(report["items"][0]["errors"])
        self.assertIsNone(report["items"][1]["nearest"])
        self.assertEqual(report["items"][2]["status"], "invalid")

    def test_excess_csv_field_is_local_failure(self):
        self.duplicate(2)
        (self.ep / "joints.csv").write_text("x" * (csv.field_size_limit() + 1), encoding="utf8")
        report = analyze(self.raw)
        self.assertEqual(report["invalid"], 1)
        self.assertEqual(report["candidate"]["sources"], 1)

    def test_full_video_detects_missing_decode_tail(self):
        with patch("train.analytics.metrics.decode", return_value=iter(range(8))):
            self.assertEqual(analyze(self.raw)["invalid"], 0)
            report = analyze(self.raw, full_video=True)
        self.assertEqual(report["invalid"], 1)
        self.assertIn("解码帧数", str(report["items"][0]["errors"]))

    def test_task_outcome_cohorts_and_neighbours(self):
        self.duplicate(2, success=False)
        self.duplicate(3, success=True, test_only=True)
        self.duplicate(4, language="抬起")
        fixtures.write(self.labels, dict(raw=str(self.raw.resolve()), episodes={
            self.ep.name: dict(task="夹起螺丝刀", outcome="success"),
            "episode_099": dict(task="抬起", outcome="failure")}))
        report = analyze(self.raw, labels=self.labels, similar_rad=0)
        self.assertEqual(report["orphan_labels"], ["episode_099"])
        self.assertEqual(report["test"]["success_rate"], 1)
        c = report["candidate"]
        self.assertEqual(c["sources"], 3)
        self.assertEqual(c["known"], 2)
        self.assertEqual(c["success_rate"], .5)
        self.assertEqual(len(c["tasks"]), 2)
        self.assertEqual(c["coverage"][0]["joints"][0]["moving"], 3)
        self.assertAlmostEqual(c["coverage"][0]["joints"][0]["travel_rad"], .24)
        first, second, test, other = report["items"]
        self.assertTrue(first["annotated"])
        self.assertEqual(first["nearest"], dict(source=second["source"], rms_rad=0.0))
        self.assertIn("轨迹近似", str(first["warnings"]))
        self.assertIsNone(test["nearest"])
        self.assertIsNone(other["nearest"])

    def test_different_config_separates_traces_and_coverage(self):
        import hashlib
        other = self.duplicate(2)
        cfg = other / "config.json"
        update(cfg, recording={"max_step_rad": .25})
        update(other / "meta.json", config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest())
        report = analyze(self.raw)
        self.assertEqual(len(report["candidate"]["coverage"]), 2)
        self.assertIsNone(report["items"][0]["nearest"])

    def test_ignore_unrelated_annotations(self):
        update(self.meta, recording_id="a" * 32, success=False)
        for label in (dict(task="夹起螺丝刀"), dict(task="夹起螺丝刀", recording_id="b" * 32),
                      dict(task="旧指令", recording_id="a" * 32)):
            fixtures.write(self.labels, dict(raw=str(self.raw.resolve()), episodes={
                self.ep.name: dict(**label, outcome="success")}))
            row, = analyze(self.raw, labels=self.labels)["items"]
            self.assertEqual(row["outcome"], "failure")
            self.assertFalse(row["annotated"])
            self.assertTrue(row["warnings"])
        update(self.labels, raw=str(self.ds))
        with self.assertRaisesRegex(ValueError, "目录不匹配"):
            build(self.raw, self.output, labels=self.labels)
        self.assertFalse(self.output.exists())

    def test_zero_fill_is_not_measured_telemetry(self):
        fixtures.table(self.ep / "telemetry.csv", [fixtures.header(fixtures.DEFAULT_NAMES)] +
                       [[t, *([0] * 21)] for t in self.case.times])
        row, = analyze(self.raw)["items"]
        self.assertIn("全零", str(row["warnings"]))
        update(self.meta, telemetry_source="zero_fill", test_only=True)
        report = analyze(self.raw)
        self.assertEqual(report["candidate"]["sources"], 0)
        self.assertEqual(report["test"]["sources"], 1)
        self.assertNotIn("peak_abs_load_pct", report["items"][0]["joints"][0])
        update(self.meta, test_only=False)
        self.assertEqual(analyze(self.raw)["invalid"], 1)

    def test_paired_mismatch_is_separate_from_raw_quality(self):
        self.case.prepare(shift=0)
        self.duplicate(2)
        report = analyze(self.raw, dataset=self.ds)
        self.assertEqual(report["candidate"]["sources"], 2)
        self.assertEqual(report["paired"]["unmapped"], ["episode_002"])
        self.assertIn("action", str(report["paired"]["issues"]))

    def test_legacy_export_cannot_hide_raw_results(self):
        update(self.ds / "source_map.json", telemetry_units=None)
        report = build(self.raw, self.output, dataset=self.ds)
        self.assertIn("遥测单位", report["paired"]["error"])
        self.assertEqual(report["candidate"]["sources"], 1)
        self.assertTrue((self.output / "index.html").is_file())

    def test_self_contained_and_untrusted_text(self):
        value = ' =1+1 </script><b>test</b>,\n"夹"'
        update(self.meta, language=value)
        report = build(self.raw, self.output)
        self.assertEqual(report, json.loads((self.output / "summary.json").read_text(encoding="utf8")))
        html = (self.output / "index.html").read_text(encoding="utf8")
        self.assertNotIn("</script><b>", html)
        self.assertNotIn("/*SCRIPT*/", html)
        embedded = html.split('type="application/json">')[1].split("</script>")[0]
        self.assertEqual(json.loads(embedded), report)
        with (self.output / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
            row, = csv.DictReader(f)
        self.assertEqual(row["task"], "'" + value)
        self.assertEqual(row["frames_20hz"], "7")
        with self.assertRaises(FileExistsError):
            build(self.raw, self.output)

    def test_safe_publication(self):
        for path in (self.raw, self.ds):
            with self.assertRaises(ValueError):
                build(self.raw, path / "new", dataset=self.ds)
            self.assertFalse((path / "new").exists())
        with patch("train.analytics.__main__.write_report", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                build(self.raw, self.output)
        self.assertFalse(self.output.exists())
        for threshold in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                analyze(self.raw, similar_rad=threshold)
