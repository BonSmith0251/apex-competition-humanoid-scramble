"""Telemetry must tolerate partial writes and distinguish budgets from completion."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training.monitor import budget_eta, clean, collect_job, json_lines


class MonitorTests(unittest.TestCase):
    def test_partial_evaluation_does_not_discard_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluations.jsonl"
            path.write_text('{"success": 0.8}\n{"success":', encoding="utf-8")
            self.assertEqual(json_lines(path), [{"success": 0.8}])

    def test_dead_or_finished_process_has_no_eta(self):
        for state, alive in [("training", False), ("curriculum_passed", True)]:
            result = budget_eta({"state": state, "last_update_seconds": 2},
                                {"iterations": 5000}, None, 1000, [], "test", alive)
            self.assertIsNone(result["seconds"])

    def test_eta_uses_wall_clock_and_time_limit(self):
        status = {"state": "training", "pid": 42, "completed_updates": 200, "last_update_seconds": 1}
        history = [{"time": 600, "updates": 100, "job_id": "test", "pid": 42}]
        result = budget_eta(status, {"iterations": 1000, "max_hours": 1}, 500, 1000, history, "test", True)
        self.assertEqual(result["seconds_per_update"], 4)
        self.assertEqual(result["seconds"], 3100)  # 3200 update ETA, capped by time budget
        self.assertIn("including evaluations", result["basis"])

    def test_different_process_samples_are_not_mixed(self):
        result = budget_eta({"state": "training", "pid": 43, "completed_updates": 200, "last_update_seconds": 2},
                            {"iterations": 1000}, None, 1000,
                            [{"time": 600, "updates": 100, "job_id": "test", "pid": 42}], "test", True)
        self.assertEqual(result["seconds"], 1600)
        self.assertIn("not yet measured", result["basis"])

    def test_dead_trainer_is_not_reported_as_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "out" / "fixture"
            run.mkdir(parents=True)
            status = run / "status.json"
            status.write_text(json.dumps({"state": "training", "pid": 42}), encoding="utf-8")
            with patch("training.monitor.ROOT", root), patch("training.monitor.process_alive", return_value=False):
                result = collect_job({"id": "test", "run_dir": "out/fixture"}, {}, 1000, [])
                self.assertEqual(result["state"], "needs_attention")
                status.write_text(json.dumps({"state": "curriculum_passed", "pid": 42}), encoding="utf-8")
                result = collect_job({"id": "test", "run_dir": "out/fixture"}, {}, 1000, [])
                self.assertEqual(result["state"], "completed")

    def test_nonfinite_values_are_valid_json(self):
        value = clean({"metric": float("nan"), "history": [float("inf"), 1]})
        self.assertEqual(json.loads(json.dumps(value, allow_nan=False)), {"metric": None, "history": [None, 1]})


if __name__ == "__main__":
    unittest.main()
