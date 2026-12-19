"""Check planner inputs without model weights."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "study"))
from replay_plans import read_plans


class PlannerReplay(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "renamed.zip"
        self.rows = [
            dict(id="a", question="First?", llm_a=""),
            dict(id="b", question="Second?", llm_a="bad plan"),
        ]

    def load(self, rows):
        with ZipFile(self.path, "w") as z:
            z.writestr("run/inference_manifest.json", "{}")
            z.writestr("run/fkgqa/plans.json", json.dumps(rows))
        return read_plans(self.path, "fkgqa", self.rows)[1]

    def test_order_and_extra_fields(self):
        self.assertEqual(
            self.load([dict(r, gold="ignored") for r in reversed(self.rows)]), self.rows[::-1]
        )

    def test_rejects_changed_cohort(self):
        for rows in [
            self.rows[:1],
            self.rows[:1] * 2,
            [self.rows[0], dict(self.rows[1], question="Changed?")],
            [self.rows[0], dict(self.rows[1], llm_a=None)],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.load(rows)
