"""Check planner inputs and archived summary consistency without model weights."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'study'))
from replay_plans import read_plans, CONFIG


class PlannerReplay(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'renamed.zip'
        self.rows = [dict(id='a', question='First?', llm_a=''),
                     dict(id='b', question='Second?', llm_a='bad plan')]

    def load(self, rows):
        with ZipFile(self.path, 'w') as z:
            z.writestr('run/inference_manifest.json', '{}')
            z.writestr('run/fkgqa/plans.json', json.dumps(rows))
        return read_plans(self.path, 'fkgqa', self.rows)[1]

    def test_order_and_extra_fields(self):
        self.assertEqual(self.load([dict(r, gold='ignored') for r in reversed(self.rows)]), self.rows[::-1])

    def test_rejects_changed_cohort(self):
        for rows in [self.rows[:1], self.rows[:1]*2, [self.rows[0],dict(self.rows[1],question='Changed?')],
                     [self.rows[0],dict(self.rows[1],llm_a=None)]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.load(rows)

    def test_archived_totals(self):
        folder = ROOT / 'results' / 'planners'
        scores = json.loads((folder/'comparison.json').read_bytes())['datasets']
        with (ROOT/'results/improvement_study/parent_free_comparison.csv').open() as f:
            primary = {r['dataset']:r for r in csv.DictReader(f) if r['configuration']==CONFIG}
        for dataset, size in [('fkgqa',800),('spider',1420)]:
            data = scores[dataset]
            self.assertEqual(data['cohort'],size)
            for rank in (1,2,3):
                group = data['scores'][str(rank)]
                self.assertEqual(int(primary[dataset][f'em{rank}']),group['original_llma']['correct'])
                for model, file in [('qwen_1565','qwen_checkpoint_1565'),('qwen_270','qwen_checkpoint_270_tok610')]:
                    saved = json.loads((folder/(file+'_summary.json')).read_bytes())[dataset]
                    self.assertEqual(saved['completed'],size)
                    row = saved['topk'][rank-1]
                    self.assertEqual(row['correct'],group[model]['correct'])
                    self.assertAlmostEqual(row['macro_f1'],group[model]['macro_f1'])
                    self.assertAlmostEqual(row['correct']/size,group[model]['accuracy'])
                new = group['qwen_270']
                self.assertEqual(new['correct']-group['qwen_1565']['correct'],
                                 new['gained_vs_old']-new['lost_vs_old'])
