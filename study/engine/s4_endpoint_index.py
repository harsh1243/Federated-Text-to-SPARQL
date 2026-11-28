"""Index independently exposed RDF endpoints from local Turtle snapshots."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from pyoxigraph import Literal, NamedNode, RdfFormat, parse

from s4_rule_grounder import normalized


BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
RDF_TYPE = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#type'
SAME_AS = 'http://www.w3.org/2002/07/owl#sameAs'
VERSION = 1

SCHEMA = """
CREATE TABLE endpoint (id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, path TEXT NOT NULL);
CREATE TABLE node (id INTEGER PRIMARY KEY, endpoint INTEGER NOT NULL, class TEXT NOT NULL,
                   population INTEGER NOT NULL, UNIQUE(endpoint, class));
CREATE TABLE route (node INTEGER NOT NULL, predicate TEXT NOT NULL, endpoint INTEGER NOT NULL,
                    support INTEGER NOT NULL, PRIMARY KEY(node, predicate, endpoint));
CREATE TABLE edge (node INTEGER NOT NULL, predicate TEXT NOT NULL, endpoint INTEGER NOT NULL,
                   target INTEGER NOT NULL, support INTEGER NOT NULL,
                   PRIMARY KEY(node, predicate, endpoint, target));
CREATE TABLE literal (key TEXT NOT NULL, node INTEGER NOT NULL, predicate TEXT NOT NULL,
                      endpoint INTEGER NOT NULL, value TEXT NOT NULL,
                      PRIMARY KEY(key, node, predicate, endpoint, value)) WITHOUT ROWID;
CREATE TABLE sample (node INTEGER NOT NULL, predicate TEXT NOT NULL, endpoint INTEGER NOT NULL,
                     value TEXT NOT NULL, PRIMARY KEY(node, predicate, endpoint, value));
CREATE TABLE identity_conflict (first INTEGER NOT NULL, second INTEGER NOT NULL,
                                disagreements INTEGER NOT NULL, PRIMARY KEY(first, second));
"""


def dataset_registry(dataset):
    """Translate benchmark storage manifests to (endpoint URL, snapshot path)."""
    if dataset == 'spider':
        manifest = json.loads((BASE / 'shard_endpoints.json').read_bytes())
        return [(row['endpoint_url'], BASE / 'shards' / row['kg_name'] / (row['class_name'] + '.ttl'))
                for row in manifest]
    manifest = json.loads((ROOT / 'FKGQA' / '_fkg_index' / 'shards.json').read_bytes())
    fed = ROOT / 'fkgqa-master' / 'fkgqa-master' / 'spider_analyses' / 'federated_datasets'
    return [(row['url'], fed / row['kg'] / row['file']) for row in manifest]


def triples(path):
    for quad in parse(path=path, format=RdfFormat.TURTLE, lenient=True):
        if isinstance(quad.subject, NamedNode):
            yield quad.subject.value, quad.predicate.value, quad.object


def build_index(output, registry, prefer_local_type=False, check_identity=False):
    """Index RDF evidence without using endpoint names or grouping metadata."""
    ordered = sorted(registry, key=lambda entry: hashlib.sha256(entry[0].encode()).digest())
    if not ordered or len({url for url, _ in ordered}) != len(ordered):
        raise ValueError('Expected a nonempty registry of unique endpoint URLs')
    for _, path in ordered:
        if not path.is_file():
            raise FileNotFoundError(path)

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='endpoint-index-', dir=output.parent) as temporary:
        built = Path(temporary) / output.name
        db = sqlite3.connect(built)
        try:
            db.executescript(f'PRAGMA user_version={VERSION}; PRAGMA journal_mode=OFF; '
                             'PRAGMA synchronous=OFF; ' + SCHEMA)
            indexed = list(enumerate(ordered, 1))
            db.executemany('INSERT INTO endpoint VALUES (?, ?, ?)',
                           ((i, url, stored_path(path)) for i, (url, path) in indexed))
            memberships = defaultdict(set)
            nodes = {}
            population = Counter()
            anchors = defaultdict(lambda: defaultdict(set))
            identity_predicates = {}
            for endpoint, (_, path) in indexed:
                for subject, predicate, obj in triples(path):
                    if predicate == RDF_TYPE and isinstance(obj, NamedNode):
                        node = nodes.setdefault((endpoint, obj.value), len(nodes) + 1)
                        if node not in memberships[subject]:
                            memberships[subject].add(node)
                            population[node] += 1
                    if check_identity and isinstance(obj, Literal):
                        if predicate not in identity_predicates:
                            local = re.split(r'[/#:]', predicate)[-1].casefold()
                            key = local.replace('_', '').replace('-', '')
                            identity_predicates[predicate] = key in {
                                'name', 'fullname', 'firstname', 'lastname', 'forename', 'surname',
                                'label', 'officialname', 'legalname', 'serialnumber', 'mbox', 'sname',
                            }
                        if identity_predicates[predicate] and obj.value.strip():
                            anchors[subject, predicate, obj.language or ''][endpoint].add(normalized(obj.value))
            db.executemany('INSERT INTO node VALUES (?, ?, ?, ?)',
                           ((node, endpoint, cls, population[node]) for (endpoint, cls), node in nodes.items()))
            print(f'Indexed {len(nodes)} observed endpoint/class placements', flush=True)
            conflicts = identity_conflicts(anchors)
            anchors.clear()
            db.executemany('INSERT INTO identity_conflict VALUES (?, ?, ?)',
                           ((*pair, count) for pair, count in conflicts.items()))
            if check_identity:
                print(f'Found {len(conflicts)} endpoint pairs with conflicting identity evidence', flush=True)
            home = {node: endpoint for (endpoint, _), node in nodes.items()}
            write_evidence(db, indexed, memberships, home, prefer_local_type, conflicts)
            db.commit()
            if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise ValueError('Endpoint index verification failed')
        finally:
            db.close()
        built.replace(output)


def stored_path(path):
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def identity_conflicts(anchors):
    agreements = Counter()
    disagreements = Counter()
    for profiles in anchors.values():
        single = sorted((endpoint, next(iter(values))) for endpoint, values in profiles.items() if len(values) == 1)
        for (first, a), (second, b) in combinations(single, 2):
            if a == b:
                agreements[first, second] += 1
            else:
                disagreements[first, second] += 1
    return {pair: count for pair, count in disagreements.items()
            if count >= 2 and count > 4 * agreements[pair]}


def write_evidence(db, indexed, memberships, home, prefer_local_type, conflicts):
    routes = Counter()
    edges = Counter()
    samples = defaultdict(set)
    literals = []
    for endpoint, (_, path) in indexed:
        for subject, predicate, obj in triples(path):
            owners = memberships.get(subject)
            if not owners or predicate == RDF_TYPE:
                continue
            if prefer_local_type and len(owners) > 1:
                # Local typing is stronger evidence about the subject of a local fact
                # than an identical IRI that happened to be minted elsewhere.
                local = [node for node in owners if home[node] == endpoint]
                owners = local or owners
            targets = memberships.get(obj.value, ()) if isinstance(obj, NamedNode) else ()
            value = obj.value if isinstance(obj, Literal) and len(obj.value) <= 256 else None
            key = normalized(value) if value else ''
            for owner in owners:
                owner_ep = home[owner]
                if conflicts and tuple(sorted((owner_ep, endpoint))) in conflicts:
                    continue
                route = (owner, predicate, endpoint)
                routes[route] += 1
                for target in targets:
                    target_ep = home[target]
                    if (predicate != SAME_AS and conflicts
                            and (tuple(sorted((endpoint, target_ep))) in conflicts
                                 or tuple(sorted((owner_ep, target_ep))) in conflicts)):
                        continue
                    edges[(*route, target)] += 1
                if key:
                    literals.append((key, *route, value))
                    if len(samples[route]) < 64:
                        samples[route].add(value)
            if len(literals) >= 10000:
                db.executemany('INSERT OR IGNORE INTO literal VALUES (?, ?, ?, ?, ?)', literals)
                literals.clear()
        if endpoint % 100 == 0 or endpoint == len(indexed):
            print(f'Indexed relation and literal evidence for {endpoint}/{len(indexed)} endpoints', flush=True)
    db.executemany('INSERT OR IGNORE INTO literal VALUES (?, ?, ?, ?, ?)', literals)
    db.executemany('INSERT INTO route VALUES (?, ?, ?, ?)', ((*k, n) for k, n in routes.items()))
    db.executemany('INSERT INTO edge VALUES (?, ?, ?, ?, ?)', ((*k, n) for k, n in edges.items()))
    db.executemany('INSERT INTO sample VALUES (?, ?, ?, ?)',
                   ((*k, value) for k, values in samples.items() for value in sorted(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('spider', 'fkgqa'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prefer-local-type', action='store_true')
    parser.add_argument('--check-identity', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path to preserve the existing index')
    build_index(args.output, dataset_registry(args.dataset), args.prefer_local_type, args.check_identity)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()
