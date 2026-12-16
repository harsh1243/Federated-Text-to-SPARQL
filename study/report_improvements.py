"""Report paired, intent-to-evaluate results from saved study records."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
from random import Random
import statistics


ROOT = Path(__file__).resolve().parent
DATASETS = ('fkgqa', 'spider')
EM = ('answer_em', 'top2_answer_em', 'top3_answer_em')
F1 = ('f1', 'top2_f1', 'top3_f1')


def read(path):
    return json.loads(path.read_bytes())


def baseline_scores(dataset):
    """Use the archived complete configuration's per-question reranker order."""
    path = ROOT / 'benchmark_results' / dataset / 'questions.jsonl.gz'
    scores = {}
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            source = row['independent']
            ordered = [source['scores'][i] for i in source['new_order']]
            scores[row['id']] = {
                **{key: any(s['exact'] for s in ordered[:k]) for k,key in enumerate(EM, 1)},
                **{key: max((s['f1'] for s in ordered[:k]), default=0.) for k,key in enumerate(F1, 1)},
            }
    return scores


def percentile(values, fraction):
    values = sorted(v for v in values if v is not None)
    return values[min(len(values) - 1, int(fraction * len(values)))] if values else None


def bootstrap(differences, seed=20261127):
    if not differences:
        return None
    rng = Random(seed)
    samples = [statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(1500)]
    return [percentile(samples, .025), percentile(samples, .975)]


def aggregate(rows, old, cohort):
    ids = set(rows)
    if ids - cohort or ids - old.keys():
        raise ValueError('Results and baseline must use the released cohort IDs')
    n = len(ids)
    result = {'cohort': len(cohort), 'completed': n, 'full_cohort': n == len(cohort)}
    if not n:
        return result
    rows = [rows[k] for k in sorted(ids)]
    paired = [old[row['id']] for row in rows]
    for i, (em, f1) in enumerate(zip(EM, F1), 1):
        result[f'em{i}'] = sum(row[em] for row in rows)
        result[f'f1_{i}'] = statistics.mean(row[f1] for row in rows)
        result[f'baseline_em{i}'] = sum(row[em] for row in paired)
        result[f'baseline_f1_{i}'] = statistics.mean(row[f1] for row in paired)
    differences = [int(row['answer_em']) - int(ref['answer_em']) for row, ref in zip(rows, paired)]
    result.update(gains=differences.count(1), losses=differences.count(-1), top1_paired_ci=bootstrap(differences),
                  abstained=sum(row['returned'] == 0 for row in rows),
                  median_seconds=statistics.median(row['seconds'] for row in rows),
                  p95_seconds=percentile([row['seconds'] for row in rows], .95),
                  mean_exec=statistics.mean(row['diagnostics'].get('query_executions', 0) for row in rows),
                  mean_compiled=statistics.mean(sum(p.get('compiled', 0) for p in row['diagnostics']['passes'])
                                                for row in rows),
                  mean_returned=statistics.mean(row['returned'] for row in rows),
                  attempts=dict(sum((Counter(row['attempts']) for row in rows), Counter())),
                  retry=sum(len(row['diagnostics']['passes']) > 1 for row in rows),
                  pre_rerank_correct_available=sum(row['survival'].get('attempted') is True for row in rows),
                  pre_rerank_unknown=sum(row['survival'].get('attempted') is None for row in rows))
    family = {}
    misses = Counter()
    for row in rows:
        if not row['answer_em']:
            diag = row['diagnostics']
            reason = (diag.get('plan_status') if diag.get('plan_status') == 'unsupported_plan' else
                      'correct_at_rank_2_or_3' if row['top3_answer_em'] else
                      'correct_executed_but_below_top_3' if row['survival'].get('attempted') is True else
                      'wrong_nonempty' if row['returned'] else
                      diag.get('failure') or 'no_fully_grounded_candidate')
            misses[reason] += 1
        for name in row['families']:
            bucket = family.setdefault(name, Counter())
            bucket['n'] += 1
            bucket['top1_correct'] += row['answer_em']
            bucket['baseline_top1_correct'] += old[row['id']]['answer_em']
    result['families'] = family
    result['top1_failure_counts'] = dict(misses)
    result['retrieval'] = {key: statistics.mean(row['retrieval'][key] for row in rows if key in row['retrieval'])
                           for key in sorted({k for row in rows for k in row['retrieval']})}
    return result


def saved_stream(path, rows):
    with gzip.open(path, 'wt', encoding='utf8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def make_report(work, out):
    import re
    out.mkdir(parents=True, exist_ok=True)
    report, predictions, diagnostics, reproduced = [], [], [], []
    for dataset in DATASETS:
        plans = {r['id']: r['llm_a'] for r in read(ROOT/'data'/dataset/'plans.json')}
        old = baseline_scores(dataset)
        baseline_rows = [read(path) for path in sorted((work/dataset/'results'/'complete_audit0').glob('*.json'))]
        if baseline_rows:
            reproduced.append(dict(dataset=dataset, rows=len(baseline_rows),
                                   fresh_top1=sum(r['answer_em'] for r in baseline_rows),
                                   archived_top1=sum(old[r['id']]['answer_em'] for r in baseline_rows),
                                   changed_top1=sum(r['answer_em'] != old[r['id']]['answer_em'] for r in baseline_rows)))
        for loc in sorted((work/dataset/'results').glob('*_audit0')):
            if loc.name.startswith('complete_'):
                continue
            rows = {}
            for path in sorted(loc.glob('*.json')):
                row = read(path)
                if 'diagnostics' not in row:
                    continue
                key = row['id']
                plan = plans[key].split(chr(96)*3)[1]
                tags = [family for family, pattern in {
                    'optional':r'\bOPTIONAL\b','union':r'\bUNION\b','negation':r'\bNOT\s+EXISTS\b',
                    'subquery':r'\bSELECT\b[\s\S]*\bSELECT\b','count':r'\bCOUNT\s*\(',
                    'aggregation':r'\b(?:SUM|AVG|MIN|MAX)\s*\(','comparison':r'\bFILTER\b',
                }.items() if re.search(pattern, plan, re.I)]
                if row.get('reference_parent_count') is not None:
                    tags.append('reference_multi_parent' if row['reference_parent_count'] > 1 else 'reference_single_parent')
                row['families'] = tags or ['plain']
                rows[key] = row
                predictions.append({k:v for k,v in row.items() if k!='diagnostics'})
                diagnostics.append(dict(id=key, dataset=dataset, configuration=loc.name,
                                        diagnostics=row['diagnostics']))
            stats = aggregate(rows, old, set(plans))
            stats.update(dataset=dataset, configuration=loc.name.removesuffix('_audit0'))
            report.append(stats)
    (out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    (out/'baseline_pilot.json').write_text(json.dumps(reproduced, indent=2)+'\n', encoding='utf8')
    saved_stream(out/'per_question_predictions.jsonl.gz', predictions)
    saved_stream(out/'stage_diagnostics.jsonl.gz', diagnostics)
    fields = ['dataset', 'configuration', 'cohort', 'completed', 'full_cohort',
              'baseline_em1', 'em1', 'baseline_f1_1', 'f1_1', 'baseline_em2', 'em2', 'baseline_f1_2',
              'f1_2', 'baseline_em3', 'em3', 'baseline_f1_3', 'f1_3', 'gains', 'losses', 'retry']
    primary = [r for r in report if r['configuration'].startswith(
        ('improved_without_soft_parent', 'improved_v1'))]
    for name, selected in (('baseline_vs_improved.csv', primary),
                           ('parent_free_comparison.csv', [r for r in primary if
                            r['configuration'].startswith('improved_without_soft_parent')]),
                           ('ablations.csv', report),
                           ('resource_usage.csv', report)):
        with (out/name).open('w', newline='', encoding='utf8') as stream:
            columns = (['dataset','configuration','completed','median_seconds','p95_seconds','mean_exec',
                        'mean_compiled','mean_returned','retry','attempts'] if name=='resource_usage.csv' else fields)
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(selected)
    lines = ['# Top-1 failure counts', '',
             'These counts describe completed records only. The full-cohort flag is in the manifest.',
             'Candidate survival covers attempted queries. An unexecuted or timed-out query has unknown correctness.',
             '', '| Dataset | Configuration | Completed | Failure category | Questions |',
             '| --- | --- | ---: | --- | ---: |']
    for row in report:
        for cause, count in sorted(row.get('top1_failure_counts', {}).items()):
            lines.append(f"| {row['dataset']} | {row['configuration']} | {row['completed']} |"
                         f" {cause.replace('_', ' ')} | {count} |")
    (out/'failure_analysis.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    make_report(args.work, args.out)
