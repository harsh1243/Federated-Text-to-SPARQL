"""Reproduce E13 selection from the repeat run's candidate and probe log.

Only the flat triple syntax emitted by the archived planner/compiler is parsed.
This is an offline selector, not a general SPARQL parser or graph executor.
"""
import re

VAR = r'\?[A-Za-z_]\w*'
IRI = r'<[^<>\s"{}]+>'
LITERAL = r'"(?:[^"\\\r\n]|\\.)*"(?:@[A-Za-z0-9-]+|\^\^'+IRI+r')?'
TRIPLE = re.compile(
    rf'SERVICE\s+{IRI}\s*\{{\s*({VAR}|{IRI})\s+({IRI})\s+'
    rf'({VAR}|{IRI}|{LITERAL})\s*\.\s*\}}', re.I)
STOP = set("has have is a the of to for in entity literal represents as its an and class with".split())
MODES = {"literal", "category", "projection", "property", "identity"}


def words(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return {w.removesuffix("s") if len(w) > 3 and not w.endswith("ss") else w
            for w in re.findall(r"[a-z0-9]+", text.lower())} - STOP


def coverage(query, atoms):
    triples = TRIPLE.findall(query)
    evidence = []
    for subject, slot, obj in atoms:
        if slot == "a":
            continue
        tokens = words(slot)
        scores = []
        for left, predicate, right in triples:
            if subject in (left, right) or obj in (left, right):
                tail = re.split(r"[/#:]", predicate[1:-1].rstrip("/"))[-1]
                scores.append(len(tokens & words(tail)) / max(1, len(tokens)))
        evidence.append(max(scores, default=0))
    return sum(evidence) / max(1, len(evidence))


def select(plan, base, probes):
    skeleton = re.search(r'```sparql\s*(.*?)```', plan, re.I | re.S)[1]
    atoms = re.findall(r'(\?\w+)\s+(a|\?\w+)\s+(\?\w+|"[^"]*"|[0-9]+)\s*\.', skeleton)
    ordered = sorted(base, key=lambda pair: pair[1] + coverage(pair[0], atoms), reverse=True)
    scheduled = {}
    for query, mode, nonempty in probes[:14]:
        if mode in MODES:
            scheduled.setdefault(query, nonempty)
    for query, _ in ordered:
        scheduled.setdefault(query, True)
    return next((q for q, ok in list(scheduled.items())[:14] if ok), None)
