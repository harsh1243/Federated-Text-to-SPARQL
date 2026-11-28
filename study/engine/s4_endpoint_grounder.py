"""Ground query skeletons over endpoint-local RDF evidence and observed joins."""

import math
import study_hooks as H
from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import combinations
from math import log1p
import re
import sqlite3

import s4_rule_grounder as D
from s4_endpoint_index import SAME_AS, VERSION


def label(iri):
    local = re.split(r'[/#:]', iri.rstrip('/#:'))[-1]
    return re.sub(r'[^\w-]', '_', local) or 'term'


class EndpointIndex:
    def __init__(self, path, compare_joins=False, slot_retrieval=False):
        self.db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
        if self.db.execute('PRAGMA user_version').fetchone() != (VERSION,):
            self.db.close()
            raise ValueError('Unsupported endpoint index version')
        self.endpoints = {i: (url, file) for i, url, file in self.db.execute('SELECT * FROM endpoint')}
        self.nodes = {i: (endpoint, cls) for i, endpoint, cls, _ in self.db.execute('SELECT * FROM node')}
        self.routes = defaultdict(list)
        self.edges = defaultdict(list)
        self.samples = defaultdict(list)
        self.route_support = {}
        self.edge_support = {}
        self.edge_max = Counter()
        self.classes = defaultdict(set)
        self.neighbors = defaultdict(Counter)
        self.terms = defaultdict(set)
        self.class_endpoints = defaultdict(set)
        self.predicate_endpoints = defaultdict(set)
        self.slot_retrieval = slot_retrieval
        local_predicates = defaultdict(set)
        self.conflicts = set()
        if self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'identity_conflict'").fetchone():
            self.conflicts.update((a, b) for a, b in self.db.execute('SELECT first, second FROM identity_conflict'))
        for endpoint, cls in self.nodes.values():
            name = label(cls)
            self.terms[endpoint].add(name)
            self.classes[endpoint].add(name)
            if slot_retrieval:
                self.class_endpoints[name].add(endpoint)
        for node, predicate, endpoint, count in self.db.execute('SELECT * FROM route ORDER BY 1, 2, 3'):
            self.routes[node].append((predicate, endpoint))
            self.route_support[node, predicate, endpoint] = count
            home, cls = self.nodes[node]
            name = label(predicate)
            self.terms[endpoint].update((label(cls), name))
            self.terms[home].add(name)
            if slot_retrieval:
                self.predicate_endpoints[name].add(endpoint)
            if endpoint == home and predicate != SAME_AS:
                local_predicates[node].add(predicate)
            self._connect(home, endpoint, count)
        for node, predicate, ep, target, count in self.db.execute('SELECT * FROM edge ORDER BY 1, 2, 3, 4'):
            self.edges[node].append((predicate, ep, target))
            self.edge_support[node, predicate, ep, target] = count
            self.edge_max[node, predicate, ep] = max(count, self.edge_max[node, predicate, ep])
            home, target_ep = self.nodes[node][0], self.nodes[target][0]
            self._connect(ep, target_ep, count)
            if ep != home:
                self._connect(home, target_ep, count)
        for node, predicate, endpoint, value in self.db.execute('SELECT * FROM sample ORDER BY 1, 2, 3, 4'):
            self.samples[node, predicate, endpoint].append(value)

        partitions = defaultdict(list)
        for node, predicates in local_predicates.items():
            partitions[self.nodes[node][1], frozenset(predicates)].append(node)
        # An exact RDF class and predicate profile supports a possible union.
        # The individual endpoint/class alternatives remain in the search.
        self.partitions = [tuple(sorted(nodes)) for nodes in partitions.values() if len(nodes) > 1]
        self.compatible_partitions = self.compatible_groups(local_predicates)
        for nodes in self.partitions:
            for left, right in combinations(nodes, 2):
                self._connect(self.nodes[left][0], self.nodes[right][0], 1)

        self.tokens = {ep: D.words(' '.join(sorted(self.terms[ep]))) for ep in self.endpoints}
        frequencies = Counter(token for tokens in self.tokens.values() for token in tokens)
        self.idf = {t: log1p(len(self.tokens) / n) for t, n in frequencies.items()}
        self.join_evidence = None
        if compare_joins:
            from s4_join_evidence import JoinEvidence
            self.join_evidence = JoinEvidence(self)

    def compatible_groups(self, profiles):
        by_class = defaultdict(list)
        for node, (_, cls) in self.nodes.items():
            if profiles[node]:
                by_class[cls].append(node)

        def compatible(left, right):
            endpoints = tuple(sorted((self.nodes[left][0], self.nodes[right][0])))
            if endpoints in self.conflicts:
                return False
            a, b = profiles[left], profiles[right]
            return a == b or (len(a & b) >= 2 and len(a & b) / len(a | b) >= .65)

        groups = []
        for nodes in by_class.values():
            clusters = []
            for node in sorted(nodes):
                group = next((g for g in clusters if all(compatible(node, other) for other in g)), None)
                if group is None:
                    clusters.append([node])
                else:
                    group.append(node)
            groups.extend(tuple(g) for g in clusters if len(g) > 1)
        return groups

    def _connect(self, a, b, support):
        if a != b:
            self.neighbors[a][b] += support
            self.neighbors[b][a] += support

    def close(self):
        self.db.close()

    def answer_literals(self, question, spec):
        requested = set(spec['entities'].values())
        requested.update(D.unquote(token) for token in re.findall(D.QUOTED, question))
        requested.update(D.unquote(token) for token in re.findall(D.QUOTED, spec['skeleton']))
        requested.update(re.findall(rf'(?:[=<>]\s*)({D.NUMBER})(?![\w.])', spec['skeleton']))
        found = defaultdict(list)
        for key in sorted({D.normalized(value) for value in requested if value}):
            for node, predicate, ep, value in self.db.execute(
                'SELECT node, predicate, endpoint, value FROM literal WHERE key = ?', (key,)
            ):
                found[node, predicate, ep].append(value)
        return found

    def slot_seeds(self, spec, rank, scores, limit):
        """Reserve seed space for distinct class and predicate slots."""
        selected = dict.fromkeys(rank[:max(1, limit // 2)])
        roles = []
        for placements, slots in (
            (self.class_endpoints, [(text, '') for text in dict.fromkeys(spec['classes'].values())]),
            (self.predicate_endpoints, spec['props'].items()),
        ):
            for slot, description in slots:
                matches = {}
                words = D.words(slot) | D.words(description)
                for name, endpoints in placements.items():
                    if not words.intersection(D.words(name)):
                        continue
                    strength = max(D.similarity(slot, name), D.similarity(description, name))
                    if strength >= .5:
                        for ep in endpoints:
                            matches[ep] = max(strength, matches.get(ep, 0.0))
                if matches:
                    roles.append(sorted(matches, key=lambda ep: (-matches[ep], -scores[ep], ep)))

        # A generic property such as "name" should not crowd out a rarer
        # role. Give each role a turn and skip endpoints already selected.
        queues = [iter(role) for role in sorted(roles, key=len)]
        for _ in range(3):
            for queue in queues:
                if len(selected) == limit:
                    return list(selected)
                endpoint = next((ep for ep in queue if ep not in selected), None)
                if endpoint is not None:
                    selected[endpoint] = None
        return list(dict.fromkeys([*selected, *rank]))[:limit]

    def shortlist(self, question, spec, exact_literals, limit, expansion, improved=False):
        terms = [D.words(text) for text in (*spec['classes'].values(), *spec['props'].values())]
        terms = [tokens for tokens in terms if tokens]
        question_tokens = D.words(question)
        literal_hits = Counter(ep for _, _, ep in exact_literals)

        def fit(tokens, endpoint):
            matches = tokens & self.tokens[endpoint]
            return sum(self.idf[t] for t in sorted(matches)) / max(1, len(tokens)) ** .5

        scores = {}
        for endpoint in self.endpoints:
            slots = [fit(tokens, endpoint) for tokens in terms]
            scores[endpoint] = (fit(question_tokens, endpoint) + .6 * max(slots, default=0)
                                + .5 * sum(slots) / max(1, len(slots))
                                + 2.5 * log1p(literal_hits[endpoint]))
            if improved:
                type_fit = max((D.similarity(role, name) for role in spec['classes'].values()
                                for name in self.classes[endpoint]), default=0)
                scores[endpoint] += 2.8 * type_fit
        rank = sorted(scores, key=lambda ep: (-scores[ep], ep))
        selected = []
        if any(scores.values()):
            selected = rank[:limit]
            if self.slot_retrieval:
                selected = self.slot_seeds(spec, rank, scores, limit)
            elif improved:
                # Reserve part of the candidate set for endpoints that fit a specific
                # entity role. A long description of one concept must not crowd out
                # a different class that is needed to join the query.
                reserved = rank[:max(1, limit // 2)]
                for role in dict.fromkeys(spec['classes'].values()):
                    role_scores = {ep: max((D.similarity(role, name) for name in self.classes[ep]), default=0)
                                   for ep in self.endpoints}
                    best = sorted(self.endpoints, key=lambda ep: (-role_scores[ep], -scores[ep], ep))[:3]
                    reserved.extend(ep for ep in best if role_scores[ep] >= .5)
                selected = list(dict.fromkeys(reserved + rank))[:limit]
        observed = set(selected)
        # Follow data-backed links and complementary placements up to three hops.
        # Endpoint identity, path and URL spelling never enter the ranking features.
        frontier = Counter()
        depth = {ep: 0 for ep in selected}
        for endpoint in selected:
            frontier.update(self.neighbors[endpoint])
            for neighbor in self.neighbors[endpoint]:
                depth.setdefault(neighbor, 1)
        for _ in range(expansion):
            candidates = {ep for ep in frontier if ep not in observed}
            if not candidates:
                break
            endpoint = min(candidates, key=lambda ep: (-scores[ep] - .35 * log1p(frontier[ep]), ep))
            selected.append(endpoint)
            observed.add(endpoint)
            if depth[endpoint] < 3:
                frontier.update(self.neighbors[endpoint])
                for neighbor in self.neighbors[endpoint]:
                    depth[neighbor] = min(depth.get(neighbor, 3), depth[endpoint] + 1)
        return selected, scores

    def evidence(self, question, spec, limit, expansion, improved=False):
        literals = self.answer_literals(question, spec)
        endpoints, scores = self.shortlist(question, spec, literals, limit, expansion, improved)
        return EndpointEvidence(self, endpoints, literals, question, scores if improved else None)


class EndpointEvidence(D.Evidence):
    def __init__(self, index, endpoints, literals, question, scores=None):
        self.endpoints = endpoints
        selected = set(endpoints)
        order = {ep: rank for rank, ep in enumerate(endpoints)}
        visible = {node for node, (ep, _) in index.nodes.items() if ep in selected}
        single = [(node,) for node in visible]
        partitions = index.compatible_partitions if scores is not None else index.partitions
        pools = [tuple(n for n in nodes if n in visible) for nodes in partitions]
        groups = single + [nodes for nodes in pools if len(nodes) > 1]
        groups.sort(key=lambda nodes: (min(order[index.nodes[n][0]] for n in nodes),
                                       -len(nodes), nodes))
        self.catalog = {}
        self.names = {}
        self.attributes = []
        self.links = defaultdict(list)
        self.paths = {}
        self.literal_cache = {}
        self.relevance = {}
        self.link_quality = {}
        self.attribute_penalties = {}
        self.field_paths = {}
        self.compare_joins = index.join_evidence is not None
        self.improved = scores is not None
        aliases_by_node = defaultdict(list)
        group_by_alias = {}
        best_relevance = max(scores.values(), default=0.0) if self.improved else 0.0
        for i, nodes in enumerate(groups):
            alias = f's{i:04d}.t'
            group_by_alias[alias] = nodes
            cls = index.nodes[nodes[0]][1]
            self.names[alias] = label(cls)
            if self.improved:
                self.relevance[alias] = max(scores[index.nodes[n][0]] for n in nodes) / max(best_relevance, 1)
            class_urls = tuple(sorted(index.endpoints[index.nodes[n][0]][0] for n in nodes))
            self.catalog[alias] = dict(class_term=':' + label(cls), class_uri=cls, class_urls=class_urls, routes={})
            for node in nodes:
                aliases_by_node[node].append(alias)

        self.identity_requested = bool(re.search(
            r'\b(?:same (?:entity|person|resource)|equivalent|identity|sameas)\b', question, re.I))
        self.identity_edges = set()
        class_targets = defaultdict(set)
        if H.enabled("no_live"):
            for node, predicate, ep, target in index.edge_support:
                class_targets[index.nodes[node][1],predicate].add(index.nodes[target][1])
        by_class = defaultdict(list)
        for node in aliases_by_node:
            by_class[index.nodes[node][1]].append(node)
        for alias, nodes in group_by_alias.items():
            values = defaultdict(set)
            placement = defaultdict(set)
            preferred = defaultdict(set)
            preferred_values = defaultdict(set)
            links = defaultdict(set)
            quality = defaultdict(float)
            for node in nodes:
                for predicate, ep in index.routes[node]:
                    if ep in selected:
                        route = (node, predicate, ep)
                        if H.enabled("no_live"):
                            # Retain the observed source/predicate placement, relax evidence
                            # for the particular target endpoint to a class-level range.
                            for typ in class_targets[index.nodes[node][1],predicate]:
                                for target in by_class[typ]:
                                    for target_alias in aliases_by_node[target]:
                                        links[predicate,target_alias].add(ep)
                        observed_literals = index.samples[route] + literals.get(route, [])
                        if observed_literals:
                            values[predicate].update(observed_literals)
                            placement[predicate].add(ep)
                            if self.compare_joins and route not in index.join_evidence.weaker_routes:
                                preferred[predicate].add(ep)
                                preferred_values[predicate].update(observed_literals)
                for predicate, ep, target in index.edges[node]:
                    if (H.enabled('no_cross_ref') and label(predicate).casefold().startswith('ref-')
                            and len({index.nodes[node][0], ep, index.nodes[target][0]}) > 1):
                        continue
                    if ep in selected:
                        for target_alias in aliases_by_node[target]:
                            links[predicate, target_alias].add(ep)
                            if self.improved:
                                route = (node, predicate, ep)
                                count = index.edge_support[(*route, target)]
                                coverage = min(1, count / index.route_support[route])
                                relative = count / index.edge_max[route]
                                strength = (coverage + relative) / 2
                                if self.compare_joins:
                                    strength *= index.join_evidence.edge_factor.get((*route, target), 1.0)
                                quality[predicate, target_alias] = max(quality[predicate, target_alias], strength)

            def add_route(predicate, eps):
                routes = self.catalog[alias]['routes']
                term = f':p{len(routes)}.{label(predicate)}'
                routes[term] = (predicate, tuple(sorted(index.endpoints[ep][0] for ep in eps)))
                return term

            for predicate in sorted(placement):
                if preferred[predicate] and preferred[predicate] != placement[predicate]:
                    term = add_route(predicate, preferred[predicate])
                    self.attributes.append(D.Attribute(alias, term, tuple(sorted(preferred_values[predicate]))))
                term = add_route(predicate, placement[predicate])
                if preferred[predicate] and preferred[predicate] != placement[predicate]:
                    self.attribute_penalties[alias, term] = .20
                # Keep the samples deterministic and let named mentions bypass the sample cap.
                self.attributes.append(D.Attribute(alias, term, tuple(sorted(values[predicate]))))
            for (predicate, target), eps in sorted(links.items()):
                if H.enabled("no_sameas") and predicate == SAME_AS:
                    continue
                term = add_route(predicate, eps)
                self._link(alias, term, target)
                if self.improved:
                    self.link_quality[alias, term] = quality[predicate, target]
                if predicate == SAME_AS:
                    self.identity_edges.add((alias, term))

        self.literal_index = {(a.table, a.term): {D.normalized(v): v for v in a.values} for a in self.attributes}
        if self.improved:
            for adjacent in self.links.values():
                adjacent.sort(key=lambda pair: -self.link_quality[pair[1].source, pair[1].term])

    def routes(self, start, end):
        """Find short observed paths once per start, bounding alternatives per target."""
        if start not in self.paths:
            paths = defaultdict(list)
            queue = deque([(start, (), frozenset({start}))])
            while queue:
                current, path, visited = queue.popleft()
                for nxt, edge in self.links[current]:
                    if (nxt in visited and nxt != start) or any(prior == edge for _, _, prior in path):
                        continue
                    if len(paths[nxt]) >= 8:
                        continue
                    extension = (*path, (current, nxt, edge))
                    paths[nxt].append(extension)
                    if len(extension) < 3 and nxt not in visited:
                        queue.append((nxt, extension, visited | {nxt}))
            self.paths[start] = paths
        return self.paths[start].get(end, ())

    def relation_routes(self, start, end):
        paths = self.routes(start, end)
        if self.identity_requested:
            return paths
        return [path for path in paths if any((edge.source, edge.term) not in self.identity_edges
                                              for _, _, edge in path)]

    def attribute_path(self, start, end):
        key = start, end
        if key not in self.field_paths:
            choices = []
            for path in self.routes(start, end):
                # The weakest join limits the evidence for the whole lookup.
                strength = min(self.link_quality[e.source, e.term] for _, _, e in path)
                choices.append((.30 * len(path) + .5 * (1 - strength), path))
            self.field_paths[key] = min(choices, key=lambda x: x[0]) if choices else (0, None)
        return self.field_paths[key]

    def path_prior(self, path):
        if not self.improved:
            return 0.0
        steps = [(edge.source, edge.term) for _, _, edge in path]
        # Penalize weak and repeated predicates even when each individual edge exists.
        strength = sum(self.link_quality[key] for key in steps) / len(steps)
        predicates = {self.catalog[source]['routes'][term][0] for source, term in steps}
        return .35 * (strength - .5) - .12 * (len(steps) - len(predicates))


class EndpointGrounder(D.Grounder):
    domain_size = 8
    beam_size = 40
    assignment_count = 22

    def table_score(self, var, table, fields, anchors):
        name = self.evidence.names[table]
        type_fit = D.similarity(self.types.get(var, ''), name)
        variable_fit = D.similarity(var, name)
        rank = 1.40 * max(type_fit, .90 * variable_fit)
        rank += .48 * self.evidence.relevance[table]
        rank += sum(choices[0].score - .12 * len(choices[0].path) for choices in fields.values())
        return rank + sum(choice.score for choice in anchors)


class FinalEndpointGrounder(EndpointGrounder):
    """Enforce arc consistency on indexed RDF paths before bounded assignment search."""

    def assignments(self):
        if not self.relations:
            return super().assignments()
        domains = self.ranked_domains()
        directed = {(s, o) for _, s, o, _ in self.relations}
        neighbors = {v: set() for v in domains}

        @lru_cache(maxsize=32768)
        def reachable(left, right):
            return bool(self.evidence.relation_routes(left, right))

        for s, o in sorted(directed):
            if s == o and not H.enabled("no_arc"):
                domains[s] = [(score, table) for score, table in domains[s] if reachable(table, table)]
            elif s != o:
                neighbors[s].add(o)
                neighbors[o].add(s)
        if not all(domains.values()):
            return []

        pending = deque((v, w) for v in sorted(domains) for w in sorted(neighbors[v]))
        while pending and not H.enabled("no_arc"):
            v, w = pending.popleft()
            forward, reverse = (v, w) in directed, (w, v) in directed
            supported = [(score, a) for score, a in domains[v]
                         if any((not forward or reachable(a, b)) and (not reverse or reachable(b, a))
                                for _, b in domains[w])]
            if not supported:
                return []
            if len(supported) < len(domains[v]):
                domains[v] = supported
                pending.extend((other, v) for other in sorted(neighbors[v] - {w}))

        H.count("arc_domain_product", math.prod(map(len,domains.values())))
        if H.enabled('record_domains'):
            H.domains('arc_domain_product',self,{v:[a for _,a in choices] for v,choices in domains.items()})
        # Keep every supported placement of a joined role until the beam considers
        # assignments together. Isolated roles retain the original local budget.
        for v in domains:
            if not neighbors[v]:
                domains[v] = domains[v][:self.domain_size]
        order = []
        remaining = set(domains)
        while remaining:
            v = min(remaining, key=lambda role: (-len(neighbors[role].intersection(order)),
                                                 len(domains[role]), -len(self.fields[role]), role))
            order.append(v)
            remaining.remove(v)
        return self.search_assignments(domains, order)
