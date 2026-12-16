"""Regression fixtures for deterministic grounding and live local RDF evaluation."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from pyoxigraph import Literal, NamedNode, RdfFormat, Store

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'study' / 'engine'))

from compiler import compile_template
from improvement_config import CONFIGS, FEATURES
from improved_grounding import ImprovedIndex, k_best
from improved_pipeline import affinity, confidence, predict_improved, rank_pool, witness_query
from logical_scopes import plan_groups, UnsupportedPlan
from s4_answer_metrics import term
from s4_eval import rewrite
from s4_endpoint_index import build_index
from s4_run_endpoint_grounded import answer_signature


NORTH = 'http://fixture.test/north/sparql'
SOUTH = 'http://fixture.test/south/sparql'
IRIS = 'http://fixture.test/rdf/'
HEADER = f'@prefix ex: <{IRIS}> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n'


def logical(question, query, classes, properties, names=None):
    slots = {'classes': classes, 'properties': properties, 'entities': names or {}}
    fence = chr(96) * 3
    return dict(question=question, llm_a=f'{fence}sparql\n{query}\n{fence}\n\n{fence}json\n'
                                      f'{json.dumps(slots)}\n{fence}')


class FixtureEncoder:
    """A deterministic retrieval stand-in. Fixture semantics do not depend on MiniLM."""

    def encode(self, texts):
        return np.ones((len(texts), 1))

    def query(self, text):
        return self.encode([text])[0]


class MemoryExecutor:
    timeout = 15

    def __init__(self, store):
        self.store = store

    def read(self, query, endpoints):
        queries = self.store.query(rewrite(query), named_graphs=[NamedNode(ep) for ep in endpoints])
        return [tuple(term.value if term else None for term in row) for row in queries]

    def evaluate(self, query, endpoints):
        try:
            rows = self.read(query, endpoints)
        except (SyntaxError, ValueError):
            return 'execution_error', 0, None
        counts = Counter(map(repr, rows))
        return 'nonempty' if rows else 'empty', len(rows), answer_signature(counts) if rows else None


class SearchTests(unittest.TestCase):
    def test_simultaneous_and_third_options(self):
        slots = [[(1., 'first'), (.9, 'second'), (.8, 'third')],
                 [(1., 'first'), (.9, 'second')]]
        choices = [tuple(option) for _, option in k_best(slots, 6)]
        self.assertEqual(choices[0], ('first', 'first'))
        self.assertIn(('second', 'second'), choices)
        self.assertIn(('third', 'second'), choices)

    def test_repeated_slot_consistency(self):
        options = [[(1., 'p'), (.9, 'q')], [(1., 'q'), (.9, 'p')]]
        rows = list(k_best(options, 8, lambda selected: selected[0] == selected[1]))
        self.assertCountEqual([values for _, values in rows], [['p', 'p'], ['q', 'q']])

    def test_full_pool_before_truncation_and_answer_diversity(self):
        pool = [dict(attempt_rank=i, ranking_score=0., answer_sha256=str(i)) for i in range(1, 6)]
        pool[4]['ranking_score'] = 1.
        pool[3]['answer_sha256'] = '5'
        self.assertEqual([row['attempt_rank'] for row in rank_pool(pool)], [5, 1, 2, 3, 4])

    def test_conflicting_nonempty_answers_can_retry(self):
        first = dict(status='nonempty', ranking_score=.55, answer_sha256='A',
                     ranking_features=dict(requested_name_count=1, name_fit=1, role_fit=.9))
        second = dict(first, ranking_score=.54, answer_sha256='B')
        self.assertIsNone(confidence([first]))
        self.assertEqual(confidence([first, second]), 'conflicting_answers')

    def test_parent_affinity_never_excludes_cross_parent(self):
        details = [{'roles': {'film': 'Film', 'person': 'Person'}}]
        self.assertGreater(affinity([NORTH, SOUTH], {NORTH: 'one', SOUTH: 'one'}, details), 0)
        self.assertEqual(affinity([NORTH, SOUTH], {NORTH: 'one', SOUTH: 'two'}, details), 0)
        self.assertEqual(affinity([NORTH, SOUTH], {}, details), 0)

    def test_exact_numeric_equivalence_and_unbound(self):
        xsd = 'http://www.w3.org/2001/XMLSchema#'
        self.assertEqual(term(Literal('417.0', datatype=NamedNode(xsd + 'decimal'))), term(Literal(417)))
        self.assertNotEqual(term(Literal(False)), term(None))


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        north = (HEADER + '''
        ex:filmA a ex:Film ; ex:title "Paper Moon" ; ex:ref-director ex:pat ;
            ex:date "2024-04-30"^^xsd:date ; ex:minutes 90 .
        ex:filmB a ex:Film ; ex:title "Summer Film" ; ex:ref-director ex:kai ;
            ex:date "2024-05-01"^^xsd:date ; ex:minutes 120 ; ex:rating "G" .
        ex:filmC a ex:Film ; ex:title "Paper Moon" ;
            ex:date "2024-05-02"^^xsd:date ; ex:minutes 90 .
        ''')
        south = HEADER + '''
        ex:pat a ex:Person ; ex:full_name "Pat Parker" ; ex:alias "P. Parker" .
        ex:kai a ex:Person ; ex:full_name "Kai Li" ; ex:alias "K. Li" .
        '''
        store = Store()
        registry = []
        for i, (uri, ttl) in enumerate(((NORTH, north), (SOUTH, south))):
            path = root / f'{i}.ttl'
            path.write_text(ttl, encoding='utf8')
            registry.append((uri, path))
            store.load(input=ttl, format=RdfFormat.TURTLE, to_graph=NamedNode(uri))
        output = root / 'index.sqlite'
        build_index(output, registry)
        cls.index = ImprovedIndex(output, None, encoder=FixtureEncoder())
        cls.addClassCleanup(cls.index.close)
        cls.executor = MemoryExecutor(store)

    def solve(self, query, classes, properties, expected, *, names=None, question='Films and people',
              exact_top=False):
        item = logical(question, query, classes, properties, names)
        pool, attempts, trace = predict_improved(item, self.index, compile_template, self.executor,
                                                 FEATURES, {NORTH: 'film', SOUTH: 'people'})
        answers = [self.executor.read(row['sparql'], row['endpoints']) for row in pool]
        expected = Counter(expected)
        self.assertTrue(any(Counter(answer) == expected for answer in answers[:1] if exact_top) or
                        (not exact_top and any(Counter(answer) == expected for answer in answers)),
                        (trace.get('failure'), trace.get('reason'), dict(attempts),
                         [(c['sparql'], a) for c, a in zip(pool, answers)]))
        self.assertLessEqual(trace['query_executions'] + trace['witness_probes'], 14)
        return pool

    def test_scoped_optional_with_missing_values(self):
        self.solve('''SELECT ?title ?classification WHERE {
            ?film a ?type . ?film ?title_prop ?title .
            OPTIONAL { ?film ?rating_prop ?classification . }
        }''', {'?type': 'Film'}, {'?title_prop': 'title', '?rating_prop': 'rating'},
                   [('Paper Moon', None), ('Summer Film', 'G'), ('Paper Moon', None)])

    def test_scope_uncertainty_and_correlation(self):
        self.solve('''SELECT ?title WHERE {
            ?film a ?type . ?film ?title_prop ?title .
            FILTER NOT EXISTS { ?film ?rating_prop ?classification . }
        }''', {'?type': 'Film'}, {'?title_prop': 'title', '?rating_prop': 'rating'},
                   [('Paper Moon',), ('Paper Moon',)])

    def test_union_preserves_bag_and_date_datatype(self):
        self.solve('''SELECT ?duration WHERE {
            { ?film a ?type . ?film ?duration_prop ?duration .
              ?film ?date_prop "2024-04-30"^^xsd:date . }
            UNION
            { ?film a ?type . ?film ?duration_prop ?duration .
              ?film ?date_prop "2024-05-02"^^xsd:date . }
        }''', {'?type': 'Film'}, {'?duration_prop': 'minutes', '?date_prop': 'date'},
                   [('90',), ('90',)])

    def test_minus_and_subquery_private_variable(self):
        self.solve('''SELECT ?title WHERE {
            ?film a ?type . ?film ?title_prop ?title .
            MINUS { ?film ?rating_prop ?classification . }
            { SELECT ?p WHERE { ?p a ?person_type . ?p ?name_prop ?film . }
              ORDER BY ASC(?p) LIMIT 1 }
        }''', {'?type': 'Film', '?person_type': 'Person'},
                   {'?title_prop': 'title', '?rating_prop': 'rating', '?name_prop': 'full name'},
                   [('Paper Moon',), ('Paper Moon',)])

    def test_false_boolean_and_zero_count(self):
        classes = {'?type': 'Film'}
        props = {'?duration_prop': 'minutes'}
        self.solve('''SELECT (EXISTS {
            ?film a ?type . ?film ?duration_prop ?duration . FILTER(?duration > 999)
        } AS ?found) WHERE {}''', classes, props, [('false',)])
        self.solve('''SELECT (COUNT(DISTINCT ?film) AS ?n) WHERE {
            ?film a ?type . ?film ?duration_prop ?duration . FILTER(?duration > 999)
        }''', classes, props, [('0',)])

    def test_order_offset_and_date_comparison(self):
        self.solve('''SELECT ?title WHERE {
            ?film a ?type . ?film ?title_prop ?title . ?film ?date_prop ?released .
            FILTER(?released >= "2024-04-30"^^xsd:date)
            FILTER EXISTS { ?film a ?type . }
        } ORDER BY DESC(?released) LIMIT 1 OFFSET 1''', {'?type': 'Film'},
                   {'?title_prop': 'title', '?date_prop': 'date'}, [('Summer Film',)])

    def test_grouped_sum_and_having(self):
        self.solve('''SELECT ?title (SUM(?length) AS ?total) WHERE {
            ?film a ?type . ?film ?title_prop ?title . ?film ?duration_prop ?length .
            FILTER EXISTS { ?film a ?type . }
        } GROUP BY ?title HAVING (SUM(?length) >= 180)''', {'?type': 'Film'},
                   {'?title_prop': 'title', '?duration_prop': 'minutes'}, [('Paper Moon', '180')])

    def test_replica_facts_do_not_duplicate_entities(self):
        shadow = 'http://fixture.test/replica/sparql'
        store = Store()
        for endpoint in (NORTH, shadow):
            store.load(input=f'<{IRIS}filmA> <{IRIS}title> "Paper Moon" .',
                       format=RdfFormat.TURTLE, to_graph=NamedNode(endpoint))
        template = 'SELECT (COUNT(?v) AS ?n) WHERE { AT s0001.t { ?f :Film.title ?v . } }'
        catalog = {'s0001.t': {'routes': {':Film.title': (IRIS + 'title', [NORTH, shadow])}}}
        query, eps = compile_template(template, catalog)
        self.assertEqual(MemoryExecutor(store).read(query, eps), [('1',)])

    def test_reverse_join_crosses_registered_parents(self):
        pool = self.solve('''SELECT ?title WHERE {
            ?director a ?person_type . ?film a ?film_type .
            ?director ?directed ?film . ?film ?title_prop ?title .
            FILTER EXISTS { ?film a ?film_type . }
        }''', {'?person_type': 'Person', '?film_type': 'Film'},
                   {'?directed': 'director', '?title_prop': 'title'},
                   [('Paper Moon',)], names={'?director': 'Pat Parker'},
                   question='Which film did Pat Parker direct?')
        self.assertTrue(any(set(row['endpoints']) == {NORTH, SOUTH} for row in pool))
        self.assertEqual(self.index.name_keys('P. Parker')[0], 'p. parker')

    def test_parent_free_configuration_ignores_registry_parents(self):
        class UnreadableParents(dict):
            def get(self, key, *default):
                raise AssertionError(f'Parent metadata was read for {key}')

        item = logical('Which film is called Summer Film?',
                       'SELECT ?film WHERE { ?film a ?type . ?film ?title ?name . }',
                       {'?type':'Film'}, {'?title':'title'}, {'?name':'Summer Film'})
        pool, _, _ = predict_improved(item, self.index, compile_template, self.executor,
                                      CONFIGS['improved_without_soft_parent'],
                                      UnreadableParents({NORTH:'parent', SOUTH:'parent'}))
        self.assertTrue(pool)
        self.assertTrue(all(candidate['parent_hint'] == 0. for candidate in pool))

    def test_invalid_physical_scope_rejected(self):
        item = logical('bad query', 'SELECT ?x WHERE { SERVICE <http://fixture.test/> { ?x a ?type . } }',
                       {'?type': 'Film'}, {})
        with self.assertRaises(UnsupportedPlan):
            plan_groups(item['llm_a'])

    def test_witness_probe_is_bounded_and_avoids_negative_scope(self):
        query = f'SELECT ?f WHERE {{ SERVICE <{NORTH}> {{ ?f <{IRIS}minutes> 999 . }} }}'
        self.assertEqual(self.executor.evaluate(witness_query(query), [NORTH])[0], 'empty')
        negative = 'SELECT ?f WHERE { FILTER NOT EXISTS { ?f ?p ?v . } }'
        self.assertIsNone(witness_query(negative))

    def test_retry_adds_answers_and_preserves_survivors(self):
        item = logical('Which films are there?', 'SELECT ?title WHERE { ?film a ?type . '
                       '?film ?title_prop ?title . }', {'?type':'Film'}, {'?title_prop':'title'})

        def candidate(value):
            sparql = (f'SELECT ?title WHERE {{ SERVICE <{NORTH}> {{ ?f <{IRIS}title> ?title . }} '
                      f'FILTER(?title = "{value}") }}')
            return dict(sparql=sparql, endpoints=[NORTH], quality=1., parent_hint=0.,
                        compiled_rank=1, placement=((), (NORTH,)), provenance=[])

        variants = ['Paper Moon', 'Summer Film']
        evidence = dict(structural_fit=.6, role_fit=.7, name_fit=0., requested_name_count=0,
                        slot_fit_mean=.6, slot_fit_min=.5, extra_hops=0)
        expanded = candidate('Summer Film')
        expanded['sparql'] = expanded['sparql'].replace('FILTER(?title = "Summer Film")', '')
        expanded['quality'] = 2.
        for use_retry in (False, True):
            with self.subTest(retry=use_retry):
                first = [candidate(value) for value in variants]
                retry = [expanded] if use_retry else []
                with patch('improved_pipeline.compile_pass', side_effect=[first, retry]), \
                        patch('improved_pipeline.candidate_features', return_value=evidence):
                    pool, _, trace = predict_improved(
                        item, self.index, compile_template, self.executor, FEATURES, matched=True)
                self.assertEqual(trace['passes'][1]['reason'], 'conflicting_answers')
                self.assertEqual(len(pool), 3 if use_retry else 2)
                self.assertEqual(pool[0]['rows'], 3 if use_retry else 2)
                self.assertLessEqual(trace['query_executions'], 8)
                self.assertTrue(all(value in {r[0] for c in pool for r in
                                               self.executor.read(c['sparql'], c['endpoints'])}
                                    for value in variants))


if __name__ == '__main__':
    unittest.main()
