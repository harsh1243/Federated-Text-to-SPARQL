"""Bounded alternatives and evidence ranking for the deterministic study."""

from collections import defaultdict
from functools import lru_cache
from heapq import heappop, heappush
import re
from time import perf_counter

import numpy as np

import s4_rule_grounder as D
from hybrid_retrieval import Catalog, HybridEvidence, HybridGrounder, HybridIndex, tokens
from improvement_config import FAST
from s4_endpoint_grounder import EndpointEvidence, label


def k_best(options, limit, valid=lambda _: True):
    """Enumerate additive choices in descending score with stable ties."""
    if any(not choices for choices in options):
        return
    start = (0,) * len(options)
    base = tuple(choices[0][0] for choices in options)
    queue, seen = [(0., start)], {start}
    accepted = 0
    # Bound even the number of invalid combinations inspected.
    for _ in range(max(1, limit) * 6):
        if not queue or accepted >= limit:
            break
        cost, ranks = heappop(queue)
        selection = [options[i][rank][1] for i, rank in enumerate(ranks)]
        if valid(selection):
            accepted += 1
            yield -cost, selection
        for i, rank in enumerate(ranks):
            if rank + 1 >= len(options[i]):
                continue
            next_ranks = (*ranks[:i], rank + 1, *ranks[i+1:])
            if next_ranks in seen:
                continue
            seen.add(next_ranks)
            next_cost = sum(base[j] - options[j][r][0] + .025 * bool(r)
                            for j, r in enumerate(next_ranks))
            heappush(queue, (next_cost, next_ranks))


class AdaptiveCatalog(Catalog):
    @lru_cache(maxsize=384)
    def channels(self, text):
        query = set(tokens(text))
        lexical = np.zeros(len(self.keys))
        for token in sorted(query & self.postings.keys()):
            positions, weights = self.postings[token]
            lexical[positions] += weights
        dense = self.vectors @ self.encoder.query(text)
        dense_order = np.argsort(-dense, kind='stable')[:32]
        lexical_order = np.argsort(-lexical, kind='stable')[:32]
        usable_lexical = lexical_order[lexical[lexical_order] > 0]
        coverage = sum(usable_lexical[0] in self.posting_positions[token]
                       for token in query & self.postings.keys()) / max(1, len(query)) if len(usable_lexical) else 0.
        return lexical, dense, usable_lexical, dense_order[dense[dense_order] > 0], coverage

    def __init__(self, documents, encoder):
        super().__init__(documents, encoder)
        self.posting_positions = {word: set(indices) for word, (indices, _) in self.postings.items()}
        self.labels = [frozenset(D.words(label(key))) if isinstance(key, str) else frozenset()
                       for key in self.keys]

    @lru_cache(maxsize=384)
    def scores(self, text):
        _, _, lexical, dense, coverage = self.channels(text)
        requested = D.words(text)
        lexical_weight = .56 if coverage >= .60 else .44
        combined = np.zeros(len(self.keys))
        for order, weight in ((lexical, lexical_weight), (dense, 1 - lexical_weight)):
            combined[order] += (weight * 11) / (11 + np.arange(len(order)))
        for i in lexical:
            if requested and requested == self.labels[i]:
                combined[i] = min(1., combined[i] + .12)
        return combined

    def features(self, text, key):
        position = self.positions.get(key)
        if position is None:
            return {}
        lex, dense, lex_order, dense_order, coverage = self.channels(text)
        def rank(order):
            found = np.flatnonzero(order == position)
            return int(found[0]) + 1 if len(found) else None
        return dict(lexical=float(lex[position]), cosine=float(dense[position]),
                    lexical_rank=rank(lex_order), dense_rank=rank(dense_order),
                    label_exact=bool(self.labels[position] and D.words(text) == self.labels[position]),
                    lexical_coverage=coverage, fused=float(self.scores(text)[position]))


class ImprovedIndex(HybridIndex):
    catalog_type = AdaptiveCatalog

    @lru_cache(maxsize=1024)
    def lookup_names(self, name, limit):
        key = D.normalized(name)
        exact = self.db.execute('SELECT key FROM literal WHERE key=? LIMIT 1', (key,)).fetchone()
        query = list(dict.fromkeys(tokens(name)))
        found = [key] if exact else []
        if not query or not any(any(c.isalpha() for c in word) for word in query):
            return tuple(found)
        phrase = '"' + ' '.join(query) + '"'
        fallback = ' OR '.join('"' + word + '"' for word in query)
        for expression in (phrase, fallback):
            candidates = self.names.execute(
                'SELECT value FROM mentions WHERE mentions MATCH ? ORDER BY rank,value LIMIT ?',
                (expression, limit * 3))
            for (value,) in candidates:
                if value not in found and (expression == phrase or len(query) == 1 or
                                           D.similarity(name, value) >= .48):
                    found.append(value)
                    if len(found) == limit:
                        return tuple(found)
        return tuple(found)

    def name_keys(self, name):
        return self.lookup_names(name, FAST.names)


def refine_sources(index, spec, selected, scores, budget):
    """Nominate up to three complementary placements with joint slot evidence."""
    if not selected:
        return selected
    chosen = set(selected)
    class_catalog = index.catalogs['class']
    predicate_catalog = index.catalogs['predicate']
    hints = tuple(dict.fromkeys(slot + ' ' + desc for slot, desc in spec['props'].items()))
    classes = tuple(dict.fromkeys(spec['classes'].values()))
    witnesses = {}
    for node, (home, uri) in index.nodes.items():
        class_fit = max((class_catalog.score(hint, uri) for hint in classes), default=.5)
        if class_fit < .35:
            continue
        for predicate, endpoint in index.routes[node]:
            fit = max((predicate_catalog.score(hint, predicate) for hint in hints), default=0.)
            if fit >= .45 and (home in chosen or endpoint in chosen):
                other = endpoint if home in chosen else home
                if other not in chosen:
                    witnesses[other] = max(witnesses.get(other, 0.), min(class_fit, fit))
    additions = sorted(witnesses, key=lambda ep: (-witnesses[ep], -scores.get(ep, 0.), ep))[:3]
    return list(dict.fromkeys([*selected[:budget.seeds], *additions, *selected]))[:budget.seeds + budget.linked]


def retrieve(index, question, spec, budget, expand_names, connected=False, refine=False, *,
             complete=None, selection_trace=None):
    """Combine independent source, slot and literal evidence in one catalog."""
    literals = index.answer_literals(question, spec)
    if expand_names and isinstance(index, ImprovedIndex):
        for mention in dict.fromkeys(spec['entities'].values()):
            keys = index.lookup_names(mention, budget.names)
            index.entity_hits[D.normalized(mention)] = keys
            for key in keys[FAST.names:]:
                for node, predicate, endpoint, value in index.db.execute(
                        'SELECT node,predicate,endpoint,value FROM literal WHERE key=?', (key,)):
                    if value not in literals[node, predicate, endpoint]:
                        literals[node, predicate, endpoint].append(value)
    started = perf_counter() if selection_trace is not None else None
    selected, scores = index.shortlist(question, spec, literals, budget.seeds, budget.linked, True)
    selected = index.cover_joined_roles(selected, spec, scores, index.endpoints)
    if connected and selected:
        chosen = set(selected)
        support = defaultdict(float)
        for endpoint in selected[:budget.seeds]:
            for neighbor, count in index.neighbors[endpoint].items():
                if neighbor not in chosen:
                    support[neighbor] += min(3, count)
        extra = sorted(support, key=lambda ep: (-scores.get(ep, 0.), -support[ep], ep))
        selected = list(dict.fromkeys([*selected[:budget.seeds], *extra[:4], *selected]))
        selected = selected[:budget.seeds + budget.linked]
    if refine:
        selected = refine_sources(index, spec, selected, scores, budget)
    if complete is not None:
        selected = complete(selected,scores,literals)
    if selection_trace is not None:
        selection_trace['shortlist_seconds'] = perf_counter() - started
    return EndpointEvidence(index, selected, literals, question, scores)


class OptionEvidence(HybridEvidence):
    def path_prior(self, path):
        return self.observed.path_prior(path)

    def describe_path(self, path):
        return tuple((self.catalog[edge.source]['routes'][edge.term][0], edge.source == src)
                     for src, _, edge in path)


class OptionGrounder(HybridGrounder):
    def __init__(self, spec, atoms, evidence, question, budget, *, joint,
                 preserve=False, type_hints=None, namespace=''):
        self.preserve_semantics = preserve
        self.beam_size, self.assignment_count = budget.beam, budget.assignments
        self.budget, self.joint = budget, joint
        self._path_results = {}
        super().__init__(spec, atoms, evidence, question, type_hints=type_hints, namespace=namespace)

    def fields_for(self, var, table):
        if self.budget.fields == 3 and not self.preserve_semantics:
            return super().fields_for(var, table)
        key = var, table
        if key not in self.field_cache:
            ev = self.evidence
            slots = {}
            for i, slot, obj, desc in self.fields[var]:
                requested = D.unquote(obj) if not obj.startswith('?') else self.spec['entities'].get(obj)
                if requested and self.preserve_semantics and not obj.startswith('?'):
                    # The compiler emits the literal unchanged. A sample gap is not a proof of absence.
                    requested = None
                choices = []
                for attr in ev.attributes:
                    bound = ev.literal(attr, requested) if requested is not None else None
                    if requested is not None and bound is None:
                        continue
                    paths = [()] if attr.table == table else ev.routes(table, attr.table)
                    if not paths:
                        continue
                    uri = ev.catalog[attr.table]['routes'][attr.term][0]
                    lexical = D.attribute_score(slot, obj, desc, attr.term)
                    fit = ev.index.catalogs['predicate'].score(slot+' '+desc, uri)
                    conditions = self.conditions[obj]
                    for path in paths[:2]:
                        score = lexical + .55 * fit - .30 * len(path)
                        hits = sum(ev.literal(attr, value) is not None for value in conditions)
                        if conditions:
                            score += .80 * hits / len(conditions) if hits else -.35
                        if obj in self.numeric:
                            sample = attr.values[:20]
                            numeric = sum(re.fullmatch(D.NUMBER, value.strip()) is not None for value in sample)
                            score += .12 if numeric * 2 >= len(sample) else -.57
                        if bound is not None:
                            score += .72 - ev.mention_penalty(requested, bound)
                        if score > -.12:
                            choices.append(D.Option(score, attr, path, bound))
                slots[i] = sorted(choices, key=lambda c: (-c.score, c.attribute.term, c.attribute.table,
                                  ev.describe_path(c.path)))[:self.budget.fields]
            self.field_cache[key] = slots
        return self.field_cache[key]

    def relation_options(self, left, right, text, subject, obj):
        ev = self.evidence
        if not isinstance(ev, OptionEvidence):
            return super().relation_options(left, right, text, subject, obj)
        key = left, right, text, subject, obj
        if key not in self._path_results:
            options = []
            for path in ev.relation_routes(left, right):
                route = ev.describe_path(path)
                names = [label(uri) for uri, _ in route]
                fit = max((D.similarity(text, name) for name in names), default=0.)
                semantic = max((ev.index.catalogs['predicate'].score(text, uri)
                                for uri, _ in route), default=0.)
                direction = .24 * (D.similarity(subject, names[0]) if not route[0][1] else 0.)
                direction += .24 * (D.similarity(obj, names[-1]) if route[-1][1] else 0.)
                score = .34 * fit + .55 * semantic + direction + .22 - .17 * (len(path) - 1)
                options.append((score + ev.path_prior(path), path))
            self._path_results[key] = sorted(options, key=lambda row: -row[0])[:self.budget.paths]
        return self._path_results[key]

    def choice_binding(self, choice):
        if isinstance(choice, D.Option):
            attr = choice.attribute
            uri = self.evidence.catalog[attr.table]['routes'][attr.term][0]
            return ((uri, True),)
        return tuple((self.evidence.catalog[edge.source]['routes'][edge.term][0], src == edge.source)
                     for src, _, edge in choice)

    def selections(self):
        for base, assignment in self.assignments()[:self.assignment_count]:
            alternatives = {}
            for i, subject, obj, text in self.relations:
                alternatives[i] = self.relation_options(assignment[subject], assignment[obj],
                                                        text, subject, obj)
            for var, table in assignment.items():
                alternatives.update({i: [(opt.score, opt) for opt in found]
                                     for i, found in self.fields_for(var, table).items()})
            indexes = sorted(alternatives)
            if any(not alternatives[i] for i in indexes):
                continue
            def consistent(choices):
                binding = {}
                for i, choice in zip(indexes, choices):
                    slot = self.triples[i][1]
                    actual = self.choice_binding(choice)
                    if binding.setdefault(slot, actual) != actual:
                        return False
                return True
            candidates = k_best([alternatives[i] for i in indexes], self.budget.variants, consistent)
            if not self.joint:
                candidates = self.single_swaps([alternatives[i] for i in indexes])
            for delta, choices in candidates:
                yield base, delta, assignment, dict(zip(indexes, choices)), alternatives

    @staticmethod
    def single_swaps(alternatives):
        best = [options[0][1] for options in alternatives]
        yield 0., best
        for i, choices in enumerate(alternatives):
            if len(choices) > 1 and choices[0][0] - choices[1][0] <= .4:
                yield choices[1][0] - choices[0][0] - .04, [*best[:i], choices[1][1], *best[i+1:]]

    def details(self, assignment, choices, alternatives):
        bindings = {}
        for i, option in choices.items():
            slot = self.triples[i][1]
            alternatives_for_slot = alternatives[i]
            best = alternatives_for_slot[0][0]
            ranked = next(p for p, (_, value) in enumerate(alternatives_for_slot) if value == option)
            bindings[str(i)] = dict(slot=slot, choice_rank=ranked + 1,
                                    score=alternatives_for_slot[ranked][0],
                                    margin=best - alternatives_for_slot[1][0] if len(alternatives_for_slot) > 1 else None,
                                    path=self.choice_binding(option),
                                    bound=option.literal if isinstance(option, D.Option) else None)
            if getattr(self.evidence, 'v2_fit', False):
                obj = self.triples[i][2]
                numeric = obj in self.numeric or bool(re.search(r'\b(?:numeric|integer|decimal|float|number) literal\b',
                                                                self.spec['props'].get(slot, ''), re.I))
                if numeric and isinstance(option, D.Option):
                    samples = option.attribute.values[:20]
                    if samples:
                        bindings[str(i)]['numeric_fit'] = sum(bool(re.fullmatch(D.NUMBER, str(value).strip()))
                                                              for value in samples) / len(samples)
        details = dict(roles={var: self.evidence.catalog[table]['class_uri']
                           for var, table in sorted(assignment.items())}, bindings=bindings,
                    anchors={var: [opt.literal for opt in self.anchors_for(var, assignment[var])]
                             for var in sorted(self.anchors.keys() & assignment.keys())})
        if getattr(self.evidence, 'v2_fit', False):
            details['role_hints'] = {var: self.types.get(var, var) for var in details['roles']}
        return details
