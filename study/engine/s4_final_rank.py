"""Deterministic intent and physical join evidence for feasible solver candidates."""

from collections import defaultdict
import json
import re

import s4_rule_grounder as D
from s4_endpoint_grounder import EndpointEvidence, EndpointIndex, label
from s4_endpoint_index import BASE, ROOT, RDF_TYPE


def repair_projection(item):
    """Recover a missing COUNT binding only with a single matching entity role."""
    raw = item.get('llm_a') or ''
    block = re.search(r'```sparql\s*(SELECT\b.*?)```', raw, re.S | re.I)
    if not block:
        return item
    parts = re.split(r'(\bWHERE\b)', block[1], maxsplit=1, flags=re.I)
    if len(parts) != 3:
        return item
    select, where, body = parts
    if not where or '(' in select or re.search(r'\b(?:SELECT|UNION|OPTIONAL)\b', body, re.I):
        return item
    projected = re.findall(D.VAR, select)
    triples = D.triple_matches(body)
    bound = {v for m in triples for v in (m[1], m[3])}
    missing = [v for v in projected if v not in bound]
    if len(missing) != 1:
        return item
    alias = missing[0]
    tokens = D.words(alias)
    if 'count' not in tokens or re.search(rf'\bAS\s+{re.escape(alias)}\b', body, re.I):
        return item
    roles = {m[1] for m in triples if m[2] == 'a' and D.words(m[1]) == tokens - {'count'}}
    grouped = re.search(r'\bGROUP\s+BY\s+((?:\?\w+\s*)+)', body, re.I)
    if len(roles) != 1 or not set(projected).difference(missing).issubset(
            set(re.findall(D.VAR, grouped[1])) if grouped else set()):
        return item
    expression = f'(COUNT(DISTINCT {next(iter(roles))}) AS {alias})'
    repaired = re.sub(re.escape(alias) + r'\b', lambda _: expression, select) + where + body
    return dict(item, llm_a=raw[:block.start(1)] + repaired + raw[block.end(1):])


def registered_parents(dataset):
    if dataset == 'spider':
        records = json.loads((BASE / 'shard_endpoints.json').read_bytes())
        return {r['endpoint_url']: r['kg_name'] for r in records}
    records = json.loads((ROOT / 'FKGQA' / '_fkg_index' / 'shards.json').read_bytes())
    return {r['url']: r['kg'] for r in records}


class FinalIndex(EndpointIndex):
    def __init__(self, path, parents=None):
        super().__init__(path, slot_retrieval=True)
        self.groups = defaultdict(list)
        if parents is not None:
            for ep, (url, _) in self.endpoints.items():
                self.groups[parents[url]].append(ep)
        self.node_ids = {(ep, cls): node for node, (ep, cls) in self.nodes.items()}
        self.ids_by_url = {url: ep for ep, (url, _) in self.endpoints.items()}
        self.incoming_support = defaultdict(dict)
        for (node, pred, ep, target), count in self.edge_support.items():
            key = (pred, ep, target)
            self.incoming_support[key][node] = count / self.route_support[node, pred, ep]

    def cover_joined_roles(self, selected, spec, scores, allowed):
        """Reserve up to three tail slots for linked, exact schema-role matches."""
        if len(selected) < 4:
            return selected
        keep = list(selected[:-3])
        anchors = set(keep)
        slots = []
        for names, vocabulary in ((spec['classes'].values(), self.class_endpoints),
                                  (spec['props'].keys(), self.predicate_endpoints)):
            for name in names:
                tokens = D.words(name)
                if not tokens:
                    continue
                matches = set().union(*(eps for field, eps in vocabulary.items()
                                        if D.words(field) == tokens))
                matches.intersection_update(allowed)
                if matches and not matches.intersection(anchors):
                    slots.append(matches)
        for matches in sorted(slots, key=len):
            if len(keep) == len(selected) or matches.intersection(keep):
                continue
            linked = [ep for ep in matches if self.neighbors[ep].keys() & anchors]
            if linked:
                keep.append(max(linked, key=lambda ep: (scores[ep], -ep)))
        return list(dict.fromkeys(keep + selected))[:len(selected)]

    def evidence(self, question, spec, limit, expansion, improved=False):
        literals = self.answer_literals(question, spec)
        if not self.groups:
            selected, scores = self.shortlist(question, spec, literals, limit, expansion, improved)
            selected = self.cover_joined_roles(selected, spec, scores, self.endpoints)
            return EndpointEvidence(self, selected, literals, question, scores)
        _, scores = self.shortlist(question, spec, literals, limit, 0, improved)
        roles = [D.words(s) for s in (*spec['classes'].values(), *spec['props'].keys()) if D.words(s)]

        def fit(members):
            vocabulary = frozenset().union(*(self.tokens[e] for e in members))
            coverage = sum(sum(self.idf[t] for t in role & vocabulary)
                           / max(sum(self.idf.get(t, 1) for t in role), 1) for role in roles)
            return max(scores[e] for e in members) + 3 * coverage / max(1, len(roles))

        members = max(self.groups.values(), key=lambda xs: (fit(xs), -min(xs)))
        selected = sorted(members, key=lambda e: (-scores[e], e))[:limit + expansion]
        selected = self.cover_joined_roles(selected, spec, scores, members)
        return EndpointEvidence(self, selected, literals, question, scores)


ATOM = re.compile(r'SERVICE\s+<([^>]+)>\s*\{\s*(' + D.VAR + r')\s+<([^>]+)>\s+'
                  r'(<[^>]+>|' + D.VAR + r')\s*\.', re.I)


def evidence_score(query, spec, atoms, index):
    """Check slot bindings and physical edges used by this particular compiled query."""
    typed = defaultdict(set)
    physical = set()
    for url, subject, predicate, obj in ATOM.findall(query):
        ep = index.ids_by_url[url]
        if predicate == RDF_TYPE:
            node = index.node_ids.get((ep, obj[1:-1]))
            if node is not None:
                typed[subject].add(node)
        else:
            physical.add((subject, predicate, ep, obj))

    concepts = []
    bindings = defaultdict(set)
    edges = []
    for subject, pred, ep, obj in sorted(physical):
        bindings[obj].add(label(pred))
        if obj in typed:
            supports = [value for target in typed[obj]
                        for node, value in index.incoming_support.get((pred, ep, target), {}).items()
                        if subject not in typed or node in typed[subject]]
            edges.append(max(supports, default=0))
    field_names = defaultdict(set)
    for m in atoms:
        subj, slot, obj = m.groups()
        if slot == 'a' and subj in typed:
            concepts.append(max(D.similarity(spec['classes'].get(obj, obj), label(index.nodes[n][1]))
                                for n in typed[subj]))
        elif obj in bindings and obj not in typed:
            for name in bindings[obj]:
                field_names[subj, name].add(obj)
            concepts.append(max(max(D.similarity(obj, name), D.similarity(slot, name))
                                for name in bindings[obj]))
    # Penalize distinct fields of one entity collapsing to the same physical predicate.
    collisions = sum(len(fields) - 1 for fields in field_names.values())
    slot_fit = sum(concepts) / max(1, len(concepts))
    edge_penalty = (1 - min(edges)) if edges else 0
    return slot_fit - .25 * edge_penalty - .2 * collisions


def rerank(item, candidates, index):
    if len(candidates) <= 1:
        return candidates
    spec, atoms = D.parse(item['llm_a'])
    scored = []
    for rank, candidate in enumerate(candidates):
        evidence = evidence_score(candidate['sparql'], spec, atoms, index)
        score = evidence - .04 * rank
        scored.append((score, rank, dict(candidate, input_rank=rank + 1, evidence_score=evidence)))
    ordered = sorted(scored, key=lambda r: (-r[0], r[1]))
    seen, distinct, repeated = set(), [], []
    for _, _, candidate in ordered:
        answer = candidate['answer_sha256']
        (repeated if answer in seen else distinct).append(candidate)
        seen.add(answer)
    return distinct + repeated
