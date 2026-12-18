"""CPU-only regression checks for checkpoint selection. No model download required."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
from checkpoint_selection import MinimumLoss, check_selection, completed_run, read_saved_run
from run_accuracy_suite import build_jobs


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"round": 1, "val_loss": 0.41, "val_acc": 84, "is_best": True},
            {"round": 2, "val_loss": 0.26, "val_acc": 83, "is_best": True},
            {"round": 3, "val_loss": 0.31, "val_acc": 87, "is_best": False},
            {"round": 4, "val_loss": 0.26, "val_acc": 88, "is_best": False},
        ]
        self.args = {"select_by": "val_loss", "patience": 10, "lr": 1e-5}

    def test_earliest_minimum_and_patience(self):
        tracker = MinimumLoss(patience=2)
        for row in self.rows:
            self.assertEqual(tracker.update(row["round"], row["val_loss"]), row["is_best"])
            self.assertEqual(tracker.early_stop, row["round"] == 4)
        self.assertEqual(tracker.best_round, 2)
        self.assertEqual(tracker.val_loss_min, 0.26)

    def test_reject_nonfinite_and_missing_metrics(self):
        for loss in [float("inf"), float("-inf"), float("nan")]:
            with self.assertRaises(ValueError):
                MinimumLoss().update(1, loss)
        for args in [{}, {"select_by": "val_acc"}]:
            with self.assertRaises(ValueError):
                check_selection(args, self.rows, 2, "test")
        with self.assertRaises(ValueError):
            check_selection(self.args, [], 0, "test")

    def test_refuse_inconsistent_saved_round(self):
        with self.assertRaises(ValueError):
            check_selection(self.args, self.rows, 4, "test")
        with self.assertRaises(ValueError):
            check_selection(self.args, self.rows[1:], 2, "test")
        self.rows[-1]["is_best"] = True
        with self.assertRaises(ValueError):
            check_selection(self.args, self.rows, 2, "test")

    def test_reuse_and_evaluation(self):
        extra = ["--lr", "1e-5", "--patience", "10"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(completed_run(root, extra))
            report = {"args": self.args, "rounds": self.rows, "best_round": 2}
            (root / "config.json").write_text(json.dumps({"args": self.args}), encoding="utf8")
            (root / "results.json").write_text(json.dumps(report), encoding="utf8")
            (root / "round_metrics.jsonl").write_text(
                "\n".join(json.dumps(row) for row in self.rows), encoding="utf8")
            self.assertTrue(completed_run(root, extra))
            with self.assertRaises(ValueError):
                completed_run(root, ["--patience", "4"])
            with self.assertRaises(ValueError):
                completed_run(root, ["--lr", "2e-5"])
            with self.assertRaises(FileNotFoundError):
                read_saved_run(root)
            (root / "best_model.pt").touch()
            self.assertEqual(read_saved_run(root)[1].best_round, 2)
            report["args"]["select_by"] = "val_acc"
            (root / "results.json").write_text(json.dumps(report), encoding="utf8")
            with self.assertRaises(ValueError):
                completed_run(root, extra)
            with self.assertRaises(ValueError):
                read_saved_run(root)

    def test_suite_settings(self):
        for suite in ("batch1_centralized", "batch1_centralized_v2", "batch1_mistral_fullrank_ms",
                      "batch1_mistral_secpfl_lr", "batch1_mistral_tail_A", "batch1_mistral_tail_B",
                      "batch1_multiseed_gap", "batch1_llama_secpfl_tau2", "batch2_ablation",
                      "batch2_ablation_tau2", "batch2_robustness"):
            jobs = build_jobs(suite, [41, 42, 43], 15)
            self.assertTrue(jobs)
            for name, _, flags in jobs:
                for flag, value in (("--select_by", "val_loss"), ("--patience", "10")):
                    self.assertEqual(flags.count(flag), 1, name)
                    self.assertEqual(flags[flags.index(flag) + 1], value, name)


if __name__ == "__main__":
    unittest.main()
