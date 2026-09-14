"""Queue dependency gates: completion, validation, artifacts, and stopped runs."""
import json
from pathlib import Path
import unittest

from training.queue_training import ROOT, load_config, prerequisite_ready, process_alive
import os


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.directory = ROOT / "out" / "queue_test_fixture"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.job = {"final_stage": "dense_navigation", "pass_rate": 0.8, "walking_retention": 0.9}
        self.evaluation = {"stage": "dense_navigation", "success": 0.9, "walking_retention": 0.95, "glitch": 0}
        self.write("status.json", {"state": "curriculum_passed"})
        self.evaluations([self.evaluation, self.evaluation])
        for name in ("last.pt", "latest.onnx"):
            (self.directory / name).write_bytes(b"test artifact presence only")

    def write(self, name, obj):
        (self.directory / name).write_text(json.dumps(obj), encoding="utf-8")

    def evaluations(self, rows):
        (self.directory / "evaluations.jsonl").write_text("\n".join(json.dumps(row) for row in rows))

    def test_requires_two_final_passing_evaluations(self):
        self.assertTrue(prerequisite_ready(self.directory, self.job)[0])
        self.evaluations([self.evaluation])
        self.assertFalse(prerequisite_ready(self.directory, self.job)[0])
        self.evaluations([dict(self.evaluation, success=0.7), self.evaluation])
        self.assertFalse(prerequisite_ready(self.directory, self.job)[0])

    def test_walking_retention_and_glitches_are_gates(self):
        for changed in (dict(walking_retention=0.5), dict(glitch=0.01), dict(stage="mixed_footing")):
            self.evaluations([self.evaluation, dict(self.evaluation, **changed)])
            self.assertFalse(prerequisite_ready(self.directory, self.job)[0])

    def test_runtime_limit_does_not_release_dependent_job(self):
        for state in ("training", "stopped", "iteration_limit", "failed"):
            self.write("status.json", {"state": state})
            self.assertFalse(prerequisite_ready(self.directory, self.job)[0])

    def test_final_artifacts_must_be_published(self):
        (self.directory / "last.pt").write_bytes(b"")
        self.assertFalse(prerequisite_ready(self.directory, self.job)[0])

    def test_queue_and_read_only_pid_check(self):
        config = load_config(ROOT / "training" / "queue.json")
        self.assertEqual([j["id"] for j in config["jobs"]],
                         ["walking_balance", "obstacle_navigation", "pushing_arm_support"])
        self.assertTrue(process_alive(os.getpid()))
        self.assertFalse(process_alive(None))


if __name__ == "__main__":
    unittest.main()
