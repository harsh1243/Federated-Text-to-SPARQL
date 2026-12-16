"""Verify improved exact-match counts against the frozen answer signatures."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def signature(rows):
    packed = json.dumps(sorted(rows.items()), ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(packed.encode()).hexdigest()


def verify(work, configuration):
    data = Path(__file__).resolve().parent / 'data'
    for dataset in ('fkgqa', 'spider'):
        frozen = data / dataset
        config = json.loads((frozen / 'cohort.json').read_bytes())
        with gzip.open(frozen / 'references.jsonl.gz', 'rt', encoding='utf8') as stream:
            refs = {row['id']: Counter(row['answers']) for row in map(json.loads, stream)}
        ids = {row['id'] for row in json.loads((frozen / 'plans.json').read_bytes())}
        assert ids == refs.keys() and len(ids) == config['eligible'], dataset
        found = set()
        correct = [0, 0, 0]
        f1_sums = [0., 0., 0.]
        scored = work / dataset / 'results' / configuration
        for file in scored.glob('*.json'):
            row = json.loads(file.read_bytes())
            key = row['id']
            assert file.stem == key and key not in found and key in ids, key
            found.add(key)
            expected = signature(refs[key])
            predictions = row['predictions']
            for index, prediction in enumerate(predictions):
                metrics = prediction['metrics']
                f1 = 2 * metrics['overlap'] / (metrics['predicted'] + refs[key].total())
                assert f1 == metrics['f1'], (key, index)
                assert (prediction['answer_sha256'] == expected) == metrics['exact'], (key, index)
            for i, (em, macro) in enumerate(zip(('answer_em','top2_answer_em','top3_answer_em'),
                                                ('f1','top2_f1','top3_f1'))):
                exact = any(item['answer_sha256'] == expected for item in predictions[:i+1])
                f1 = max((item['metrics']['f1'] for item in predictions[:i+1]), default=0.)
                assert row[em] == exact and row[macro] == f1, (key, i, exact)
                correct[i] += exact
                f1_sums[i] += f1
        if found:
            counts = ', '.join(f'@{i+1} {value}/{len(found)} ({value/len(found):.2%}), '
                               f'F1 {f1_sums[i]/len(found):.2%}' for i, value in enumerate(correct))
            print(f'{dataset} {len(found)}/{len(ids)} verified. {counts}')
        else:
            print(f'{dataset} has no saved results for {configuration}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--configuration', default='improved_v1_audit0')
    options = parser.parse_args()
    verify(options.work, options.configuration)
