import gzip
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Release(unittest.TestCase):
    def test_same_questions(self):
        for dataset, size in [("fkgqa", 800), ("spider", 1420)]:
            by_model = []
            for model in ["LLMA", "Qwen"]:
                with gzip.open(ROOT / "plans" / f"{dataset}_{model}.json.gz") as stream:
                    rows = json.load(stream)
                self.assertEqual(len(rows), size)
                self.assertTrue(all(set(r) == {"question", "id", "llm_a"} for r in rows))
                by_model.append({r["id"]: r["question"] for r in rows})
            self.assertEqual(by_model[0], by_model[1])
            self.assertEqual(len(by_model[0]), size)
