"""Run with python -m unittest discover -s reports -p test_audit.py."""
import unittest

from audit import paired, score
from qald4.selector import select


def result(rows):
    return {"status": "success", "result": {
        "head": {"vars": ["x", "label"]}, "results": {"bindings": rows}}}


class AuditTests(unittest.TestCase):
    def test_only_first_declared_variable(self):
        uri = {"type": "uri", "value": "urn:a"}
        label = {"type": "literal", "value": "A"}
        rows = result([{"label": label, "x": uri}])
        self.assertEqual(score(rows, {("uri", "urn:a")}, False)[0], 0)
        self.assertEqual(score(rows, {("uri", "urn:a")}, True)[0], 1)
        self.assertEqual(score(rows, {("string", "A")}, True)[0], 0)
        self.assertEqual(score(result([{"x": uri}]*2), {("uri", "urn:a")}, False)[0], 1)

    def test_empty_requires_success(self):
        for first in (False, True):
            self.assertEqual(score(result([]), set(), first)[0], 1)
            self.assertEqual(score({"status": "timeout"}, set(), first)[0], 0)
            self.assertEqual(score(result([]), {("number", 0)}, first)[0], 0)

    def test_false_ask(self):
        row = {"status": "success", "result": {"boolean": False}}
        self.assertEqual(score(row, {("boolean", False)}, False)[0], 1)

    def test_selection_budget(self):
        plan = "```sparql SELECT ?x WHERE { ?x a ?c . } ```"
        probes = [(str(i), "literal", False) for i in range(14)]
        self.assertIsNone(select(plan, [("native", 1)], probes))
        self.assertEqual(select(plan, [("native", 1)], probes[:-1]), "native")
        self.assertEqual(select(plan, [("native", 1)], [("alt", "identity", True)]), "alt")

    def test_paired(self):
        self.assertEqual(paired({1: 1}, {1: 1})["p"], 1)
        with self.assertRaises(ValueError):
            paired({1: 1}, {2: 1})
