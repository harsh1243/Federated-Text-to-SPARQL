"""Rerank archived execution candidates on Kaggle without importing the graphs."""
import argparse
import gzip
import json
from pathlib import Path

from study import ROOT, read
from hybrid_retrieval import HybridIndex
from hybrid_rerank import rerank_order


def replay(dataset, output, limit):
    data = ROOT / 'data' / dataset
    plans = {p['id']: p for p in read(data / 'plans.json')}
    index = HybridIndex(data / 'index.sqlite', ROOT / 'encoder')
    totals = {}
    try:
        with gzip.open(ROOT / 'benchmark_results' / dataset / 'questions.jsonl.gz', 'rt', encoding='utf8') as stream:
            for i, line in enumerate(stream):
                if limit and i >= limit:
                    break
                row = json.loads(line)
                for mode in ('independent', 'parent'):
                    entry = row[mode]
                    order = rerank_order(plans[row['id']], entry['candidates'], index.catalogs)
                    scores = [entry['scores'][j] for j in order]
                    for k in (1, 2, 3):
                        stat = totals.setdefault((mode, k), dict(questions=0, correct=0, f1_sum=0.,
                                                                  matching_archived_orders=0))
                        stat['questions'] += 1
                        stat['correct'] += any(s['exact'] for s in scores[:k])
                        stat['f1_sum'] += max((s['f1'] for s in scores[:k]), default=0.)
                        stat['matching_archived_orders'] += order == entry['new_order']
    finally:
        index.close()
    report = []
    for (mode, k), stat in totals.items():
        n = stat['questions']
        report.append(dict(dataset=dataset, mode=mode, k=k, **stat,
                           accuracy=stat['correct']/n, macro_f1=stat['f1_sum']/n))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=('fkgqa', 'spider'))
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    replay(args.dataset, args.output, args.limit)
