"""Replay saved improved rankings on identical executed candidate pools."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from verify_improvement_results import signature


ROOT = Path(__file__).resolve().parent


def feature_bonus(candidate):
    f = candidate['ranking_features']
    return (.12 * f['slot_fit_mean'] + .035 * f['slot_fit_min']
            + .08 * f['proposal_quality'] - .025 * min(4, f['extra_hops']))


def ordered(pool, bonus):
    return sorted(pool, key=lambda c: (-(c['ranking_score'] - bonus(c)), c['attempt_rank']))


def main(work, output, config):
    with output.open('w', encoding='utf8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('dataset', 'completed', 'cohort', 'ranking_replay', 'top1_correct',
                         'correct_query_in_executed_pool', 'top1_accuracy'))
        for dataset in ('fkgqa','spider'):
            dt = ROOT/'data'/dataset
            loc = work/dataset/'results'/config
            with gzip.open(dt/'references.jsonl.gz', 'rt', encoding='utf8') as references:
                expected = {r['id']: signature(Counter(r['answers'])) for r in map(json.loads, references)}
            variants = {
                'full_ranker': lambda _: 0.,
                'without_extra_ranking_features': feature_bonus,
                'without_parent_affinity': lambda c: c['ranking_features']['parent_hint'],
                'without_named_witness': lambda c: {'witnessed': .025, 'impossible_on_selected_graphs': -.035}.get(
                    c['ranking_features']['witness'], 0.),
            }
            correct = Counter()
            seen = set()
            availability = 0
            for file in loc.glob('*.json'):
                row = json.loads(file.read_bytes())
                key = row['id']
                seen.add(key)
                answer = expected[key]
                pool = row['diagnostics'].get('pool', [])
                availability += any(c['answer_sha256'] == answer for c in pool)
                for label, bonus in variants.items():
                    rank = ordered(pool, bonus)
                    got = bool(rank and rank[0]['answer_sha256'] == answer)
                    if label == 'full_ranker' and got != row['answer_em']:
                        raise ValueError(f'Archived Top-1 differs from replay for {key}.')
                    correct[label] += got
            for label in variants:
                writer.writerow((dataset, len(seen), len(expected), label, correct[label], availability,
                                 correct[label]/len(seen) if seen else ''))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--configuration', default='improved_v1_audit0')
    args = parser.parse_args()
    main(args.work, args.out, args.configuration)
