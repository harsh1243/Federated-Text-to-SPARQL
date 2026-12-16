"""Ground a frozen logical skeleton with schema, FK and literal evidence."""

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import math
import study_hooks as H
import itertools
import json
import re

import s4_grounded as G
import s4_solver as S


VAR = r'\?[A-Za-z_][A-Za-z_0-9]*'
QUOTED = r'''(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')'''
NUMBER = r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
TRIPLE = re.compile(rf'(?<![\w?])({VAR})\s+(a|{VAR})\s+'
                    rf'({VAR}|{QUOTED}|{NUMBER}|true|false)(?:\s*\.|(?=\s*}}))')
VALUE_TOKENS = {'id', 'name', 'date', 'year', 'time', 'description', 'number', 'amount', 'code'}
STOP = set('has of the is for a from by value type class entity relation links given '
           'subject object numeric text string literal attribute with their its to in ref'.split())
SYNONYMS = {'identifier': 'id', 'surname': 'last name', 'familyname': 'last name',
            'forename': 'first name', 'fullname': 'full name', 'hiredate': 'hire date',
            'founddate': 'found date', 'countryname': 'country name',
            'birthdate': 'birth date', 'birthyear': 'birth year', 'salary': 'salary earnings',
            'dept': 'department', 'prof': 'professor', 'fname': 'first name', 'lname': 'last name',
            'facid': 'faculty id', 'stuid': 'student id', 'cname': 'college name',
            'pname': 'name', 'position': 'position', 'ppos': 'position',
            'yr': 'year', 'phone': 'phone', 'tel': 'phone', 'mgr': 'manager',
            'qty': 'quantity', 'cnt': 'count', 'num': 'number', 'dob': 'birth date',
            'staff': 'staff employee', 'maker': 'maker manufacturer',
            'employee': 'employee staff', 'state': 'state province', 'title': 'title name',
            'pettype': 'pet type', 'governmentform': 'government form', 'surfacearea': 'surface area',
            'locations': 'location', 'postcode': 'postcode zip code', 'zipcode': 'zip code',
            'disposition': 'disposition status outcome'}


@lru_cache(maxsize=18000)
def words(text):
    raw = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
    out = []
    for token in re.findall(r'[a-z0-9]+', raw.casefold()):
        if token.endswith('ies') and len(token) > 4:
            token = token[:-3] + 'y'
        elif token.endswith('s') and len(token) > 3 and not token.endswith(('ss', 'us')):
            token = token[:-1]
        out.extend(w for w in SYNONYMS.get(token, token).split() if w not in STOP)
    return frozenset(out)


@lru_cache(maxsize=18000)
def grams(text):
    text = ' '.join(sorted(words(text)))
    return frozenset(text[i:i + 3] for i in range(len(text) - 2))


def overlap(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / (len(a) * len(b)) ** .5


@lru_cache(maxsize=80000)
def similarity(query, name):
    lexical = overlap(words(query), words(name))
    return max(lexical, .83 * overlap(grams(query), grams(name)))


def unquote(term):
    if term.startswith('"'):
        try:
            return json.loads(term)
        except ValueError:
            pass
    if term.startswith(('"', "'")):
        return term[1:-1]
    return term


def normalized(value):
    return ' '.join(value.casefold().split())


@dataclass(frozen=True)
class Edge:
    source: str
    term: str
    target: str


@dataclass(frozen=True)
class Attribute:
    table: str
    term: str
    values: tuple


@dataclass(frozen=True)
class Option:
    score: float
    attribute: Attribute
    path: tuple
    literal: str | None = None


class Evidence:
    def __init__(self, idx, catalog, source, prefix, dataset):
        self.catalog = {k: v for k, v in catalog.items() if k.startswith(prefix + '.')}
        self.names = {alias: alias.split('.', 1)[1] for alias in self.catalog}
        self.attributes = []
        self.links = defaultdict(list)
        self.paths = {}
        if dataset == 'spider':
            by_url = {entry['url']: a for a, entry in self.catalog.items()}
            for alias, entry in self.catalog.items():
                for predicate, values in idx.values_by_shard.get(entry['url'], ()):
                    if '#' in predicate and G._term(predicate) in entry['terms']:
                        self.attributes.append(Attribute(alias, G._term(predicate), tuple(values)))
                for predicate, target in idx.fk_out.get(entry['url'], ()):
                    if target in by_url and '#' in predicate:
                        term = G._term(predicate)
                        if term in entry['terms']:
                            self._link(alias, term, by_url[target])
        else:
            for alias, entry in self.catalog.items():
                for term, (uri, _) in entry['routes'].items():
                    values = idx.values.get(source, {}).get(uri, ())
                    if values:
                        self.attributes.append(Attribute(alias, term, tuple(sorted({v for v, _ in values}))))
                    target = idx.ref_target.get(source, {}).get(uri)
                    if target and prefix + '.' + target in self.catalog:
                        self._link(alias, term, prefix + '.' + target)
        self.attributes.sort(key=lambda a: (a.table, a.term))
        self.literal_index = {(a.table, a.term): {normalized(v): v for v in a.values}
                              for a in self.attributes}
        self.literal_cache = {}

    def _link(self, src, term, dst):
        edge = Edge(src, term, dst)
        if (dst, edge) not in self.links[src]:
            self.links[src].append((dst, edge))
        if (src, edge) not in self.links[dst]:
            self.links[dst].append((src, edge))

    def routes(self, start, end):
        key = (start, end)
        if key not in self.paths:
            paths = []
            queue = [(start, (), {start})]
            for current, path, visited in queue:
                if len(path) >= 3:
                    continue
                for nxt, edge in self.links[current]:
                    if any(prior == edge for _, _, prior in path):
                        continue
                    extension = path + ((current, nxt, edge),)
                    if nxt == end:
                        paths.append(extension)
                    elif nxt not in visited:
                        queue.append((nxt, extension, visited | {nxt}))
            self.paths[key] = paths
        return self.paths[key]

    def relation_routes(self, start, end):
        return self.routes(start, end)

    def path_prior(self, path):
        return 0.0

    def literal(self, attr, value):
        key = (attr.table, attr.term, value)
        if key not in self.literal_cache:
            self.literal_cache[key] = self._match_literal(attr, value)
        return self.literal_cache[key]

    def _match_literal(self, attr, value):
        items = self.literal_index[(attr.table, attr.term)]
        key = normalized(value)
        variants = [key]
        if len(key) > 4 and key.endswith(('s', 'an')):
            variants.append(key[:-1])
        for variant in variants:
            if variant in items:
                return items[variant]
        if len(items) <= 12 and len(key) >= 4:
            aliases = [v for k, v in items.items() if len(k) >= 3 and
                       (key.startswith(k + '-') or key.startswith(k + ' '))]
            if len(aliases) == 1:
                return aliases[0]
        if len(items) <= 100 and len(key) >= 6 and not key.isdecimal():
            ranked = sorted(((SequenceMatcher(None, key, v).ratio(), k)
                             for v, k in items.items() if abs(len(v) - len(key)) <= 3), reverse=True)
            if ranked and ranked[0][0] >= .87 and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .065):
                return ranked[0][1]
        return None


def attribute_score(slot, obj, description, term):
    name = term.split('.', 1)[1]
    hints = f'{slot} {obj}'
    weight = .62 * max(similarity(slot, name), similarity(obj, name))
    weight += .28 * similarity(description, name) + .10 * similarity(hints, name)
    want, actual = words(hints) & VALUE_TOKENS, words(name) & VALUE_TOKENS
    if 'name' in want and 'id' in actual and 'id' not in want:
        weight -= .55
    if 'id' in want and 'id' not in actual and 'name' in actual:
        weight -= .45
    if want and actual and not want.intersection(actual):
        weight -= .14
    if re.search(r'type|category', obj, re.I):
        weight += .35 if re.search(r'type|category|form', name, re.I) else -.21
    return weight


def options(evidence, table, slot, obj, desc, literal=None, evidence_values=(), numeric=False):
    out = []
    compare_joins = getattr(evidence, 'compare_joins', False)
    for attr in evidence.attributes:
        bound = evidence.literal(attr, literal) if literal is not None else None
        if literal is not None and bound is None:
            if not H.enabled("no_entity"):
                continue
            bound = str(literal)
        if attr.table == table:
            path = ()
            cost = 0
        elif compare_joins:
            cost, path = evidence.attribute_path(table, attr.table)
            if path is None:
                continue
        else:
            paths = evidence.routes(table, attr.table)
            if not paths:
                continue
            path = min(paths, key=len)
            cost = .30 * len(path)
        score = attribute_score(slot, obj, desc, attr.term) - cost
        if compare_joins:
            score -= evidence.attribute_penalties.get((attr.table, attr.term), 0)
        if evidence_values:
            fit = sum(evidence.literal(attr, value) is not None for value in evidence_values)
            score += .80 * fit / len(evidence_values) if fit else -.35
        if numeric:
            sample = attr.values[:20]
            numerical = sum(re.fullmatch(NUMBER, v.strip()) is not None for v in sample)
            score += .12 if numerical * 2 >= len(sample) else -.57
        if bound is not None:
            score += .72
        if score > -.12:
            out.append(Option(score, attr, path, bound))
    return sorted(out, key=lambda x: (-x.score, x.attribute.term, x.attribute.table))[:3]


def ranked_paths(evidence, left, right, text, left_role, right_role):
    options = []
    for path in evidence.relation_routes(left, right):
        labels = [edge.term.split('.', 1)[1] for _, _, edge in path]
        labels += [evidence.names[dst] for _, dst, _ in path[:-1]]
        score = .34 * max((similarity(text, label) for label in labels), default=0)
        score += .22 - .17 * (len(path) - 1)
        score += evidence.path_prior(path)
        first_from, _, first = path[0]
        last_from, _, last = path[-1]
        if first.target == first_from:
            score += .24 * similarity(left_role, first.term.split('.', 1)[1])
        if last.source == last_from:
            score += .24 * similarity(right_role, last.term.split('.', 1)[1])
        options.append((score, path))
    return sorted(options, key=lambda x: -x[0])[:2]


def parse(raw):
    spec = S.parse_llm_a(raw)
    text = spec['skeleton']
    text = re.sub(r'(?im)(^[ \t]*ORDER\s+BY[^\r\n]+?)\s+\.[ \t]*$', r'\1', text)
    text = re.sub(r'(?im)(^[ \t]*ORDER\s+BY\s+)([^\r\n]+?)\s+(ASC|DESC)[ \t]*$',
                  lambda m: f'{m[1]}{m[3].upper()}({m[2]})', text)
    misplaced = re.search(r'(?im)\n([ \t]*ORDER\s+BY[^\r\n]+)\s*}\s*\Z', text)
    if misplaced and text[:misplaced.start()].count('{') - text[:misplaced.start()].count('}') == 1:
        text = text[:misplaced.start()] + '\n}\n' + misplaced[1].strip()
    spec['skeleton'] = text
    atoms = triple_matches(text)
    instances = {m[1] for m in atoms} | {m[3] for m in atoms if m[2] != 'a'}
    collide = {m[2] for m in atoms if m[2] in instances and m[2] in spec['props']}
    if collide:
        replacement = {v: f'?_schemaPredicate{i}' for i, v in enumerate(sorted(collide))}
        for match in reversed(atoms):
            if match[2] in replacement:
                text = text[:match.start(2)] + replacement[match[2]] + text[match.end(2):]
        for old, name in replacement.items():
            spec['props'][name] = old + ' ' + spec['props'].pop(old)
    head = re.split(r'\bWHERE\b', text, maxsplit=1, flags=re.I)[0]
    visible = set(re.findall(VAR, head))
    types = [m for m in triple_matches(text) if m[2] == 'a']
    for i, match in reversed(list(enumerate(types))):
        subj, _, category = match.groups()
        if category not in visible or not re.search(r'\btype\b', spec['classes'].get(category, ''), re.I):
            continue
        cls, prop = f'?_schemaClass{i}', f'?_categoryProp{i}'
        spec['classes'][cls] = ' '.join(sorted(words(subj)))
        spec['classes'].pop(category, None)
        spec['props'][prop] = f'{subj} {category} category type'
        text = text[:match.start()] + f'{subj} a {cls} .\n{subj} {prop} {category} .' + text[match.end():]
    spec['skeleton'] = text
    matches = triple_matches(spec['skeleton'])
    return spec, matches


def triple_matches(text):
    protected = [(m.start(), m.end()) for m in G.TOKEN.finditer(text) if m['string'] or m['comment']]
    return [m for m in TRIPLE.finditer(text)
            if all(not (start <= m.start() < end) for start, end in protected)]


def collapse_literal_entities(spec, matches, evidence):
    """Fold a logical leaf into a column when its named value is observed there."""
    terms = [m.groups() for m in matches]
    head = re.split(r'\bWHERE\b', spec['skeleton'], maxsplit=1, flags=re.I)[0]
    outside = spec['skeleton']
    for match in reversed(matches):
        outside = outside[:match.start()] + ' ' + outside[match.end():]
    edits = {}
    used_anchors = set()
    alias_replacements = {}
    for i, (s, p, v) in enumerate(terms):
        if p == 'a' or not v.startswith('?'):
            continue
        outgoing = [(j, o) for j, (subj, pred, o) in enumerate(terms) if subj == v and pred != 'a']
        typed = [j for j, (subj, pred, _) in enumerate(terms) if subj == v and pred == 'a']
        incoming = [j for j, (_, pred, obj) in enumerate(terms) if pred != 'a' and obj == v]
        if len(incoming) != 1 or not typed or len(outgoing) > 1:
            continue
        anchor = v
        value = spec['entities'].get(v)
        if outgoing:
            _, child = outgoing[0]
            if child.startswith(('"', "'")):
                value = unquote(child)
            elif child in spec['entities'] and not any(t[0] == child for t in terms):
                anchor = child
                value = spec['entities'][child]
            else:
                continue
        removed = [*typed, *(j for j, _ in outgoing)]
        span = spec['skeleton'][matches[min(i, *removed)].start():matches[max(i, *removed)].end()]
        if any(t['open'] or t['close'] for t in G.TOKEN.finditer(span)):
            continue
        if value is not None and v not in set(re.findall(VAR, head)):
            linked = [attr for attr in evidence.attributes if evidence.literal(attr, value) is not None
                      and attribute_score(p, v, spec['props'].get(p,''), attr.term) >= .47]
            obj = json.dumps(value, ensure_ascii=False)
        elif not value and not outgoing:
            linked = [attr for attr in evidence.attributes
                      if similarity(p, attr.term.split('.', 1)[1]) >= .68
                      and attribute_score(p, v, spec['props'].get(p,''), attr.term) >= .64]
            obj = v
        else:
            continue
        if not linked:
            continue
        if obj == v:
            compared = {}
            for named, literal in spec['entities'].items():
                pattern = rf'(?:{re.escape(v)}\s*=\s*{re.escape(named)}\b|{re.escape(named)}\s*=\s*{re.escape(v)}\b)'
                if (re.search(pattern, outside) and named not in set(re.findall(VAR, head)) and
                        len(re.findall(rf'{re.escape(named)}\b', outside)) == len(re.findall(pattern, outside))):
                    compared[named] = literal
            if compared:
                attr = next((a for a in linked if all(evidence.literal(a, x) is not None
                                                       for x in compared.values())), None)
                if attr is None:
                    continue
                for named, literal in compared.items():
                    alias_replacements[named] = json.dumps(evidence.literal(attr, literal), ensure_ascii=False)
                    for j, (subject, _, _) in enumerate(terms):
                        if subject == named:
                            edits[j] = ''
                    used_anchors.add(named)
        edits[i] = f'{s} {p} {obj} .'
        edits.update({j: '' for j in removed})
        used_anchors.update((anchor, v))
    if not edits:
        return None
    text = spec['skeleton']
    for i, replacement in sorted(edits.items(), reverse=True):
        match = matches[i]
        text = text[:match.start()] + replacement + text[match.end():]
    if alias_replacements:
        text = re.sub(VAR, lambda m: alias_replacements.get(m.group(), m.group()), text)
    present = set(re.findall(VAR, text))
    newer = dict(spec, skeleton=text, entities={k: v for k, v in spec['entities'].items() if k not in used_anchors},
                 props={k: v for k, v in spec['props'].items() if k in present},
                 classes={k: v for k, v in spec['classes'].items() if k in present})
    return newer, triple_matches(text)


class Grounder:
    domain_size = 5
    beam_size = 24
    assignment_count = 12
    preserve_semantics = False

    def __init__(self, spec, matches, evidence, question, *, type_hints=None, namespace=''):
        self.spec, self.matches, self.evidence = spec, matches, evidence
        self.question = question
        self.triples = [m.groups() for m in matches]
        self.namespace = namespace
        self.instances = {s for s, _, _ in self.triples}
        self.instances.update(o for _, p, o in self.triples if p != 'a' and o in (type_hints or {}))
        self.types = {v: t for v, t in (type_hints or {}).items() if v in self.instances}
        self.types.update({s: spec['classes'].get(o, '') for s, p, o in self.triples if p == 'a'})
        self.anchors = {v: name for v, name in spec['entities'].items() if v in self.instances}
        question_words = words(question)
        for v, kind in self.types.items() if not self.preserve_semantics else ():
            name = kind.strip().split()[:2]
            if len(name) == 1 and any(
                    self.evidence.literal(attr, name[0]) is not None and len(attr.values) <= 12
                    and re.search('type|category', attr.term.split('.', 1)[1], re.I)
                    for attr in self.evidence.attributes):
                self.anchors.setdefault(v, name[0])
            if v in self.anchors:
                continue
            hints = words(v) & words(kind) & question_words
            categories = {normalized(value) for attr in self.evidence.attributes
                          if 0 < len(attr.values) <= 16 and
                          not words(attr.term.split('.', 1)[1]) & {'id', 'year', 'date'}
                          for value in attr.values
                          if len(words(value)) == 1 and len(normalized(value)) > 2
                          and words(value) <= hints and
                          not any(words(value) == words(label) for label in evidence.names.values())}
            if len(categories) == 1:
                self.anchors[v] = next(iter(categories))
        self.fields = defaultdict(list)
        self.relations = []
        for i, (s, p, o) in enumerate(self.triples):
            if p == 'a':
                continue
            desc = spec['props'].get(p, '')
            if o in self.instances:
                self.relations.append((i, s, o, p + ' ' + desc))
            else:
                self.fields[s].append((i, p, o, desc))
        self.field_cache = {}
        self.anchor_cache = {}
        self.conditions = defaultdict(set)
        for match in re.finditer(rf'({VAR})\s*=\s*({QUOTED}|{NUMBER})(?![\w.])', spec['skeleton'], re.I):
            self.conditions[match[1]].add(unquote(match[2]))
        self.year_vars = set()
        for match in re.finditer(rf'\bYEAR\s*\(\s*({VAR})\s*\)\s*=\s*(\d{{4}})', spec['skeleton'], re.I):
            self.year_vars.add(match[1])
            self.conditions[match[1]].add(match[2])
        self.numeric = set(re.findall(rf'({VAR})\s*(?:[<>]=?)\s*{NUMBER}', spec['skeleton']))
        self.numeric.update(re.findall(rf'\b(?:AVG|SUM)\s*\(\s*({VAR})\s*\)', spec['skeleton'], re.I))

    def fields_for(self, var, table):
        key = (var, table)
        if key not in self.field_cache:
            self.field_cache[key] = {i: options(self.evidence, table, p, o, d,
                                                unquote(o) if not o.startswith('?') else self.spec['entities'].get(o),
                                                sorted(self.conditions[o]), o in self.numeric)
                                     for i, p, o, d in self.fields[var]}
        return self.field_cache[key]

    def anchors_for(self, var, table):
        key = (var, table)
        if key in self.anchor_cache:
            return self.anchor_cache[key]
        name = self.anchors.get(var)
        found = []
        if name:
            found = options(self.evidence, table, '?name', '?name', 'name', name)
            if not found and len(name.split()) == 2:
                first, last = name.split()
                left = options(self.evidence, table, '?first_name', '?first_name', 'first name', first)
                right = options(self.evidence, table, '?last_name', '?last_name', 'last name', last)
                if left and right and left[0].attribute != right[0].attribute:
                    found = [left[0], right[0]]
                    self.anchor_cache[key] = found
                    return found
        self.anchor_cache[key] = found[:1]
        return found[:1]

    def table_score(self, var, table, fields, anchors):
        label = self.evidence.names[table]
        return (.78 * max(similarity(self.types.get(var, ''), label), similarity(var, label))
                + sum(c[0].score for c in fields.values()) + sum(c.score for c in anchors))

    def ranked_domains(self):
        domains = {}
        field_sizes = {}
        field_choices = defaultdict(list)
        for v in sorted(self.instances):
            field_sizes[v] = 0
            scored = []
            for table in self.evidence.names:
                fields = self.fields_for(v, table)
                anchors = self.anchors_for(v, table)
                if any(not c for c in fields.values()) and not H.enabled("no_class"):
                    continue
                field_sizes[v] += 1
                if H.enabled('record_domains'):
                    field_choices[v].append(table)
                if v in self.anchors and not anchors:
                    continue
                evidence = self.table_score(v, table, {i:opts for i,opts in fields.items() if opts}, anchors)
                scored.append((evidence, table))
            domains[v] = sorted(scored, key=lambda p: (-p[0], p[1]))
        H.count("raw_role_product", len(self.evidence.names)**len(domains) if domains else 0)
        H.count("field_domain_product", math.prod(field_sizes.values()) if domains else 0)
        product = math.prod(map(len, domains.values())) if domains else 0
        H.count("anchored_domain_product",product)
        if not self.relations: H.count("arc_domain_product",product)
        if H.enabled('record_domains'):
            H.domains('raw_role_product',self,{v:self.evidence.names for v in domains})
            H.domains('field_domain_product',self,{v:field_choices[v] for v in domains})
            allowed={v:[a for _,a in choices] for v,choices in domains.items()}
            H.domains('anchored_domain_product',self,allowed)
            if not self.relations:H.domains('arc_domain_product',self,allowed)
        return domains

    def assignments(self):
        domains = {v: choices[:self.domain_size] for v, choices in self.ranked_domains().items()}
        if not all(domains.values()):
            return []
        order = sorted(domains, key=lambda v: (len(domains[v]), -len(self.fields[v]), v))
        return self.search_assignments(domains, order)

    def relation_options(self, left, right, text, subject, obj):
        return ranked_paths(self.evidence, left, right, text, subject, obj)

    def search_assignments(self, domains, order):
        beam = [(0.0, {})]
        path_scores = {}
        for v in order:
            extended = []
            for weight, assignment in beam:
                for score, table in domains[v]:
                    trial = dict(assignment, **{v: table})
                    for i, s, o, text in self.relations:
                        if v in (s, o) and s in trial and o in trial:
                            key = (i, trial[s], trial[o])
                            if key not in path_scores:
                                paths = self.relation_options(trial[s], trial[o], text, s, o)
                                path_scores[key] = paths[0][0] if paths else None
                            if path_scores[key] is None:
                                break
                            score += path_scores[key]
                    else:
                        extended.append((weight + score, trial))
            beam = sorted(extended, key=lambda p: -p[0])[:self.beam_size]
        H.count("complete_beam_assignments",len(beam))
        if H.enabled('record_domains'):
            for _,assignment in beam:
                H.domains('complete_beam_assignments',self,{v:[a] for v,a in assignment.items()})
        return beam

    def candidates(self):
        for base, assignment in self.assignments()[:self.assignment_count]:
            variations = {}
            for i, s, o, text in self.relations:
                variations[i] = self.relation_options(assignment[s], assignment[o], text, s, o)
            for v, table in assignment.items():
                for i, opts in self.fields_for(v, table).items():
                    variations[i] = [(o.score, o) for o in opts]
            if any(not values for values in variations.values()):
                continue  # Deferred field validation still requires an executable template.
            yield base, self.render(assignment, {i: xs[0][1] for i, xs in variations.items()})
            for i, choices in variations.items():
                if len(choices) > 1 and choices[0][0] - choices[1][0] <= .4:
                    selected = {j: xs[0][1] for j, xs in variations.items()}
                    selected[i] = choices[1][1]
                    yield base - (choices[0][0] - choices[1][0]) - .04, self.render(assignment, selected)

    def render(self, assignment, choices, *, fragments=False):
        by_triple = defaultdict(list)
        filters = defaultdict(list)
        value_attributes = {}
        variables = set(re.findall(VAR, self.spec['skeleton']))
        via = {}
        new_id = itertools.count()

        def new_var():
            while True:
                name = f'?_ground{self.namespace}{next(new_id)}'
                if name not in variables:
                    variables.add(name)
                    return name

        def walk(i, path, start, destination=None, alternative=None):
            for n, (src, dst, edge) in enumerate(path):
                last = n == len(path) - 1
                if last and destination:
                    end = destination
                else:
                    key = (start, edge, dst, alternative if edge.target == src else None,
                           i if fragments else None)
                    if key not in via:
                        via[key] = new_var()
                    end = via[key]
                if edge.source == src:
                    by_triple[i].append((src, start, edge.term, end))
                else:
                    by_triple[i].append((dst, end, edge.term, start))
                start = end
            return start

        literal_groups = defaultdict(set)
        for i, choice in choices.items():
            if isinstance(choice, Option) and choice.literal is not None:
                literal_groups[(self.triples[i][0], choice.attribute, choice.path)].add(choice.literal)

        def bind(i, v, option, obj):
            compatible = literal_groups[(v, option.attribute, option.path)]
            branch = option.literal if len(compatible) > 1 else None
            subj = walk(i, option.path, v, alternative=branch)
            if option.literal is not None and not (self.preserve_semantics and obj and
                                                    not obj.startswith('?')):
                if not obj or not obj.startswith('?'):
                    obj = new_var()
                filters[i].append(f'FILTER(STR({obj}) = {json.dumps(option.literal, ensure_ascii=False)})')
            by_triple[i].append((option.attribute.table, subj, option.attribute.term, obj))
            if obj and obj.startswith('?'):
                value_attributes[obj] = option.attribute

        for i, (s, p, o) in enumerate(self.triples):
            table = assignment[s]
            if p == 'a':
                by_triple[i].append((table, s, 'a', ':' + self.evidence.names[table]))
            elif o in self.instances:
                walk(i, choices[i], s, o)
            else:
                bind(i, s, choices[i], o)
        for v in sorted(self.anchors.keys() & assignment.keys()):
            i = next(i for i, (s, p, o) in enumerate(self.triples) if s == v or
                     (self.preserve_semantics and p != 'a' and o == v))
            for option in self.anchors_for(v, assignment[v]):
                bind(i, v, option, None)

        text = self.spec['skeleton']
        head = re.split(r'\bWHERE\b', text, maxsplit=1, flags=re.I)[0]
        projections = re.sub(r'\([^()]*\)', '', head)
        replacements = {}
        for v in sorted(self.instances & set(re.findall(VAR, projections))) if not self.preserve_semantics else ():
            request = '?id' if re.search(r'\b(?:ids?|identifiers?)\b', self.question, re.I) else '?name'
            existing = [o for _, _, o, _ in self.fields[v] if o.startswith('?') and
                        words(o) & words(request)]
            if existing:
                replacements[v] = existing[0]
                continue
            opts = options(self.evidence, assignment[v], v, request, request)
            if opts and opts[0].score >= .32:
                i = next(i for i, (s, _, _) in enumerate(self.triples) if s == v)
                replacements[v] = new_var()
                bind(i, v, opts[0], replacements[v])

        if fragments:
            return [self._render_atoms([i], by_triple, filters) for i in range(len(self.matches))]
        result = []
        pos = 0
        group = []
        for i, m in enumerate(self.matches):
            if group and text[self.matches[group[-1]].end():m.start()].strip():
                pos = self._render_group(result, text, pos, group, by_triple, filters)
                group = []
            group.append(i)
        if group:
            pos = self._render_group(result, text, pos, group, by_triple, filters)
        result.append(text[pos:])
        query = ''.join(result)
        if self.preserve_semantics:
            return query
        for var in sorted(self.year_vars):
            attr = value_attributes.get(var)
            if attr and attr.values and all(re.fullmatch(r'\d{4}', v.strip()) for v in attr.values):
                query = re.sub(rf'\bYEAR\s*\(\s*{re.escape(var)}\s*\)',
                               f'xsd:integer(STR({var}))', query, flags=re.I)

        def typed_equality(match):
            var, term = match.groups()
            attr = value_attributes.get(var)
            if attr is None:
                return match.group()
            actual = self.evidence.literal(attr, unquote(term))
            if actual is None:
                return match.group()
            return f'STR({var}) = {json.dumps(actual, ensure_ascii=False)}'

        query = re.sub(rf'({VAR})\s*=\s*({QUOTED}|{NUMBER})(?![\w.])', typed_equality, query)
        if replacements:
            before, where, body = re.split(r'(\bWHERE\b)', query, maxsplit=1, flags=re.I)
            before = re.sub(VAR, lambda m: replacements.get(m.group(), m.group()), before)
            tail = body.rfind('}')
            if tail >= 0:
                modifiers = body[tail + 1:]
                group = re.search(r'\bGROUP\s+BY\s+(.+?)(?=\bHAVING\b|\bORDER\b|\bLIMIT\b|$)',
                                  modifiers, re.I | re.S)
                if group:
                    additions = [value for old, value in replacements.items()
                                 if old in re.findall(VAR, group[1]) and value not in re.findall(VAR, group[1])]
                    modifiers = (modifiers[:group.end(1)].rstrip() + ' ' + ' '.join(additions)
                                 + ' ' + modifiers[group.end(1):])
                body = body[:tail + 1] + modifiers
            query = before + where + body
        query = add_frequency_projection(query, self.question)
        return query

    def _render_group(self, result, text, pos, group, by_triple, filters):
        start = self.matches[group[0]].start()
        end = self.matches[group[-1]].end()
        result.append(text[pos:start])
        result.append(self._render_atoms(group, by_triple, filters))
        return end

    @staticmethod
    def _render_atoms(group, by_triple, filters):
        atoms = defaultdict(list)
        for i in group:
            for alias, s, p, o in by_triple[i]:
                atoms[alias].append(f'{s} {p} {o} .')
        body = '\n'.join('AT ' + alias + ' { ' + ' '.join(dict.fromkeys(triples)) + ' }'
                         for alias, triples in atoms.items())
        return body + '\n' + '\n'.join(f for i in group for f in filters[i])


def add_frequency_projection(query, question):
    order = re.search(r'\bORDER\s+BY\s+(?:ASC|DESC)\s*\(\s*(COUNT\s*\([^()]+\))\s*\)', query, re.I)
    if not order:
        return query

    def depth(pos):
        level = 0
        for token in G.TOKEN.finditer(query, 0, pos):
            if token['open'] or token['source']:
                level += 1
            elif token['close']:
                level -= 1
        return level

    scope = depth(order.start())
    projections = list(re.finditer(r'\bSELECT\b(.*?)\bWHERE\b', query[:order.start()], re.I | re.S))
    primary = next((m for m in reversed(projections) if depth(m.start()) == scope), None)
    if primary is None or re.search(r'\bCOUNT\b', primary[1], re.I):
        return query
    groups = re.finditer(r'\bGROUP\s+BY\b', query[primary.end():order.start()], re.I)
    if not any(depth(primary.end() + m.start()) == scope for m in groups):
        return query
    count = order[1] if re.search(r'\b(?:distinct|different|types)\b', question, re.I) else 'COUNT(*)'
    alias = '?_groundFrequency'
    while alias in query:
        alias += '_'
    edits = [(order.start(1), order.end(1), alias),
             (primary.end(1), primary.end(1), f' ({count} AS {alias}) ')]
    expected_parent = scope - 1
    for parent in reversed([m for m in projections if m.start() < primary.start()]):
        if depth(parent.start()) != expected_parent:
            continue
        if re.search(r'\b(?:COUNT|SUM|AVG|MIN|MAX)\b', parent[1], re.I):
            break
        edits.append((parent.end(1), parent.end(1), ' ' + alias + ' '))
        expected_parent -= 1
    for start, end, replacement in sorted(edits, reverse=True):
        query = query[:start] + replacement + query[end:]
    return query
