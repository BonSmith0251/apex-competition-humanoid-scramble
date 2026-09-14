"""Regression tests: Windows status-file readers cannot terminate training."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from training.train_walk import write_json


class StatusWriteTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / "out" / "status_lock_test.json"
        self.path.parent.mkdir(exist_ok=True)
        write_json(self.path, {"iteration": 1})

    def test_transient_lock_retries(self):
        original = os.replace
        calls = []

        def locked_then_released(source, target):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError(32, "file busy")
            return original(source, target)

        with patch("training.train_walk.os.replace", side_effect=locked_then_released):
            self.assertTrue(write_json(self.path, {"iteration": 2}))
        self.assertEqual(len(calls), 3)
        self.assertEqual(json.loads(self.path.read_text())["iteration"], 2)

    def test_persistent_lock_skips_and_next_update_recovers(self):
        with patch("training.train_walk.os.replace", side_effect=PermissionError(32, "file busy")):
            self.assertFalse(write_json(self.path, {"iteration": 3}))
        self.assertEqual(json.loads(self.path.read_text())["iteration"], 1)
        self.assertTrue(write_json(self.path, {"iteration": 4}))
        self.assertEqual(json.loads(self.path.read_text())["iteration"], 4)


if __name__ == "__main__":
    unittest.main()
