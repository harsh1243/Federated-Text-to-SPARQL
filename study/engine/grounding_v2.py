"""Scope-preserving alternatives and bounded evidence for opt-in Grounding V2."""

from functools import lru_cache
import json
import re
from urllib.parse import unquote, urlsplit

import s4_grounded as G
from s4_rule_grounder import VAR, words

COUNT = rf'COUNT\s*\(\s*(?:DISTINCT\s+)?(?P<counted>{VAR})\s*\)'
ALIAS = rf'\(\s*{COUNT}\s+AS\s+(?P<alias>{VAR})\s*\)'
HEAD = re.compile(rf'^\s*SELECT\s+(?P<distinct>DISTINCT\s+)?(?P<owner>{VAR})(?:\s+{ALIAS})?\s+WHERE\s*$', re.I)
SPECIAL = re.compile(r'\b(?:UNION|MINUS|EXISTS|BIND|VALUES|SERVICE|GRAPH)\b', re.I)
FIELD_WORDS = {'name': {'name', 'label'}, 'identifier': {'id', 'identifier'}}
POSITIVE = re.compile(r'\b(?:at least one|one or more|with any)\b', re.I)
ZERO = re.compile(r'\b(?:zero|no |none|even|regardless|whether|without|including all)\b', re.I)
SHOW_COUNT = re.compile(r'\b(?:and|along with|together with)\s+(?:(?:their|the|its)\s+)?(?:count|total|how many|number of)\b', re.I)
STOP = frozenset('http https www schema ontology rdf org com net entity literal relationship numeric text value property resource'.split())


@lru_cache(maxsize=16384)
def label_words(uri):
    parsed = urlsplit(str(uri))
    return words(unquote(parsed.fragment or parsed.path.rstrip('/').rsplit('/', 1)[-1])) - STOP


def overlap(left, right):
    return len(left & right) / max(1, len(left | right))


def semantic_features(question, spec, groups, index):
    """Score actual bindings once per logical role or slot."""
    query = words(question) - STOP
    classes, properties = index.catalogs['class'], index.catalogs['predicate']
    role_scores, slot_scores, direction, connectivity, literal_types = {}, {}, {}, {}, {}
    for group in groups:
        for role, uri in group['roles'].items():
            hint = group.get('role_hints', {}).get(role, role)
            key = role, hint
            fit = .66 * classes.score(hint, uri) + .24 * overlap(words(hint), label_words(uri))
            fit += .10 * overlap(query, label_words(uri))
            role_scores[key] = min(role_scores.get(key, 1.), fit)
        for binding in group['bindings'].values():
            slot, path = binding['slot'], binding['path']
            if not path:
                continue
            hint = slot + ' ' + spec['props'].get(slot, '')
            scores = [(.65 * properties.score(hint, uri) + .25 * overlap(words(hint), label_words(uri))
                       + .10 * overlap(query, label_words(uri))) for uri, _ in path]
            score = sum(scores) / len(scores)
            slot_scores[slot] = min(slot_scores.get(slot, 1.), score)
            direction[slot] = min(direction.get(slot, 1.), float(all(forward for _, forward in path)))
            connectivity[slot] = min(connectivity.get(slot, 1.), 1 / len(path))
            if 'numeric_fit' in binding:
                literal_types[slot] = min(literal_types.get(slot, 1.), binding['numeric_fit'])
    def channel(scores):
        return sum(scores.values()) / len(scores) if scores else 0.
    return dict(role=channel(role_scores), slot=channel(slot_scores),
                weakest=min(slot_scores.values(), default=0.), direction=channel(direction),
                connectivity=channel(connectivity), literal_type=channel(literal_types) if literal_types else .5)


def field_supported(uri, kind, class_hint):
    tokens = label_words(uri) - words(class_hint)
    return bool(tokens & FIELD_WORDS[kind]) and tokens <= FIELD_WORDS[kind] | {'preferred', 'display', 'canonical'}


def outer_type(groups, text, owner):
    outer = groups[0]
    typed = {a[3] for a in outer.atoms if a[1] == owner and a[2] == 'a'}
    for i, group in enumerate(groups):
        if group.parent != 0 or group.kind != 'subquery':
            continue
        body = [(j, g) for j, g in enumerate(groups) if g.parent == i and g.kind == 'bgp']
        if len(body) != 1:
            continue
        _, local = body[0]
        projection = re.fullmatch(rf'\s*SELECT\s+(?:DISTINCT\s+)?((?:{VAR}\s+)+)WHERE\s*',
                                  text[group.opening + 1:local.opening], re.I)
        if projection and owner in re.findall(VAR, projection[1]):
            typed.update(a[3] for a in local.atoms if a[1] == owner and a[2] == 'a')
    return next(iter(typed)) if len(typed) == 1 else None


def logical_choices(question, spec, groups):
    """Yield conservative edits of a parsed plan. Existing scopes stay in place."""
    text = spec['skeleton']
    if not groups or groups[0].parent is not None or groups[0].kind != 'bgp':
        return
    safe = G.TOKEN.sub(lambda token: ' ' * len(token[0]) if token['comment'] or token['string']
                       else token[0], text)
    if SPECIAL.search(safe) or any(g.kind not in {'bgp', 'optional', 'subquery'} for g in groups):
        return
    outer = groups[0]
    head, tail = text[:outer.opening], text[outer.closing + 1:]
    match = HEAD.fullmatch(head)
    if not match:
        return
    owner, counted, alias = match['owner'], match['counted'], match['alias']
    class_slot = outer_type(groups, safe, owner)
    if not class_slot or owner in spec['entities']:
        return

    ranked_count = re.search(rf'\bORDER\s+BY\s+(?:ASC|DESC)\s*\(\s*{COUNT}\s*\)', tail, re.I)
    counted = counted or (ranked_count['counted'] if ranked_count else None)
    grouped = re.match(rf'\s*GROUP\s+BY\s+{re.escape(owner)}(?![\w?])'
                       r'(?=\s*(?:HAVING\b|ORDER\b|LIMIT\b|OFFSET\b|$))', tail, re.I)
    used = set(re.findall(VAR, text)) | spec['entities'].keys()
    if not {'?v2Count', '?v2Display', '?v2Raw', '?v2Field'}.isdisjoint(used):
        return
    base = text[:outer.closing + 1]
    if grouped and counted and not alias and ranked_count and SHOW_COUNT.search(question):
        introduction = f' ({ranked_count[0].split("(", 1)[1].rsplit(")", 1)[0].strip()} AS ?v2Count)'
        new_head = head[:match.end('owner')] + introduction + head[match.end('owner'):]
        yield dict(spec, skeleton=new_head + text[outer.opening:]), 'requested_count', .12, None

    observed_optional = any(group.parent == 0 and group.kind == 'optional' and any(
        a[3] == counted or a[1] == counted for a in group.atoms) for group in groups)
    if (grouped and counted and observed_optional and POSITIVE.search(question) and not ZERO.search(question)
            and not re.search(r'\bHAVING\b', tail, re.I)):
        constrained = (tail[:grouped.end()] + f' HAVING (COUNT({counted}) > 0)' + tail[grouped.end():])
        yield dict(spec, skeleton=base + constrained), 'required_count_match', .09, None

    requested = {kind for kind, cues in FIELD_WORDS.items()
                 if any(re.search(rf'\b{cue}s?\b', question, re.I) for cue in cues)}
    if not requested and re.search(r'\b(?:uri|iri)s?\b', question, re.I):
        yield spec, 'resource_uri', .25, None
        return
    if len(requested) > 1 or re.search(
            r'\b(?:uri|iri|resource|title|code|address|email|phone|date|first name|last name|full name)s?\b',
            question, re.I):
        return
    per_owner = bool(grouped and alias and re.search(r'\b(?:each|every|per)\b', question, re.I))
    if not requested and not per_owner:
        return
    if (alias or re.search(r'\b(?:GROUP|HAVING)\b', tail, re.I)) and not grouped:
        return
    if match['distinct'] and not grouped and tail.strip():
        return
    kind = next(iter(requested), 'name')
    class_hint = spec['classes'][class_slot]
    # Reuse a single field already present for the owner. Consistency checks in the
    # solver bind both appearances to the same predicate.
    existing = {a[2] for a in outer.atoms if a[1] == owner and a[2] in spec['props']
                and words(a[2] + ' ' + spec['props'][a[2]]) & FIELD_WORDS[kind]}
    if len(existing) > 1:
        return
    slot = next(iter(existing), '?v2Field')
    properties = {**spec['props'], **({slot: f'{class_hint} {kind} literal'} if not existing else {})}
    type_filter = ('isLiteral(?v2Raw)' if kind == 'identifier' else
                   'isLiteral(?v2Raw) && (datatype(?v2Raw) = xsd:string || lang(?v2Raw) != "")')
    lookup = (f' OPTIONAL {{ {{ SELECT {owner} (SAMPLE(?v2Raw) AS ?v2Display) WHERE {{ '
              f'{owner} a {class_slot} . {owner} {slot} ?v2Raw . FILTER({type_filter}) '
              f'}} GROUP BY {owner} HAVING (COUNT(DISTINCT ?v2Raw) = 1) }} }} ')
    projection = head[:match.start('owner')] + '?v2Display' + head[match.end('owner'):]
    if match['distinct']:
        projection = re.sub(r'^\s*SELECT\s+DISTINCT\s+', 'SELECT ', projection, count=1, flags=re.I)
    if match['distinct'] and not grouped:
        skeleton = projection + '{ { ' + base + ' } ' + lookup + '}'
    else:
        if grouped:
            tail = tail[:grouped.end()] + ' ?v2Display' + tail[grouped.end():]
        skeleton = projection + text[outer.opening:outer.closing] + '\n' + lookup + '}' + tail
    yield dict(spec, skeleton=skeleton, props=properties), kind, .22 if requested else .08, (slot, kind, class_hint)


def plan_envelope(spec):
    fence = chr(96) * 3
    slots = dict(classes=spec['classes'], properties=spec['props'], entities=spec['entities'])
    return f"{fence}sparql\n{spec['skeleton']}\n{fence}\n{fence}json\n{json.dumps(slots)}\n{fence}"


def proposals(original, item, spec, atoms, scopes, observed, index, budget, flags, diagnostics):
    from logical_scopes import plan_groups, UnsupportedPlan

    def emit(logical_spec, patterns, groups, kind, bonus, required_field=None):
        try:
            for score, template, details in original(
                    item, logical_spec, patterns, groups, observed, index, budget, flags):
                if required_field:
                    slot, field_kind, class_hint = required_field
                    paths = [b['path'] for g in details for b in g['bindings'].values() if b['slot'] == slot]
                    if not paths or any(len(p) != 1 or not p[0][1] or
                                        not field_supported(p[0][0], field_kind, class_hint) for p in paths):
                        continue
                features = semantic_features(item['question'], logical_spec, details, index) if 'v2_fit' in flags else {}
                fit = sum(features.get(key, 0.) * weight for key, weight in
                          (('role', .16), ('slot', .28), ('weakest', .24), ('direction', .12),
                           ('connectivity', .10), ('literal_type', .10)))
                adjustment = bonus + .10 * fit
                yield score + adjustment, template, details, logical_spec, patterns, kind, features, adjustment
        except UnsupportedPlan as error:
            diagnostics.setdefault('variant_failures', {})[kind] = str(error)

    yield from emit(spec, atoms, scopes, 'original', 0.)
    if 'v2_projection' not in flags:
        return
    try:
        _, groups = (spec, scopes) if scopes else plan_groups(plan_envelope(spec))
    except UnsupportedPlan as error:
        diagnostics.setdefault('variant_failures', {})['scope'] = str(error)
        return
    for alt, kind, bonus, required in logical_choices(item['question'], spec, groups):
        diagnostics.setdefault('variants', []).append(kind)
        try:
            grounded_spec, parsed = plan_groups(plan_envelope(alt))
        except UnsupportedPlan as error:
            diagnostics.setdefault('variant_failures', {})[kind] = str(error)
            continue
        patterns = sorted((m for group in parsed for m in group.atoms), key=lambda m: m.start())
        yield from emit(grounded_spec, patterns, parsed, kind, bonus, required)

