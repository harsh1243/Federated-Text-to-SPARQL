"""Frozen post-ranking of the returned three candidates."""
from collections import defaultdict
import re
import s4_rule_grounder as D
from s4_endpoint_index import RDF_TYPE
from s4_final_rank import ATOM, repair_projection
from hybrid_retrieval import tokens

QUOTED = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*' ''', re.X)


def name_tokens(text):
    return tuple(tokens(text))


def requested_names(question, spec):
    """Use explicit mentions independently corroborated by the question."""
    words = name_tokens(question)
    values = list(spec['entities'].values())
    values.extend(D.unquote(s) for s in QUOTED.findall(spec['skeleton']))
    names = {name_tokens(v) for v in values if isinstance(v, str)}
    return {n for n in names if n and any(words[i:i+len(n)] == n for i in range(len(words)))}


def grounding_fit(query, spec, atoms, names, catalogs):
    classes, fields, edges = defaultdict(set), defaultdict(set), defaultdict(set)
    for _, subject, predicate, obj in ATOM.findall(query):
        if predicate == RDF_TYPE and obj.startswith('<'):
            classes[subject].add(obj[1:-1])
        elif predicate != RDF_TYPE:
            fields[obj].add(predicate)
            edges[subject, obj].add(predicate)
    roles = []
    for match in atoms:
        subject, slot, obj = match.groups()
        if slot == 'a':
            uris = classes[subject]
            description = subject + ' ' + spec['classes'].get(obj, obj)
            catalog = catalogs['class']
        else:
            # A direct binding is stronger evidence than a predicate elsewhere
            # in the query. A field can also be reached through a join path.
            uris = edges[subject, obj] or (fields[obj] if obj not in classes else set())
            description = slot + ' ' + spec['props'].get(slot, '')
            catalog = catalogs['predicate']
        roles.append(max((catalog.score(description, uri) for uri in uris), default=0.0))
    literals = {name_tokens(D.unquote(s)) for s in QUOTED.findall(query)}
    fidelity = len(names & literals) / len(names) if names else 0.0
    return sum(roles) / max(len(roles), 1), fidelity


def rerank_order(item, candidates, catalogs):
    if len(candidates) <= 1:
        return list(range(len(candidates)))
    spec, atoms = D.parse(repair_projection(item)['llm_a'])
    names = requested_names(item['question'], spec)
    scored = []
    for i, c in enumerate(candidates):
        role_fit, name_fit = grounding_fit(c['sparql'], spec, atoms, names, catalogs)
        prior = c['evidence_score'] - .04 * (c['input_rank'] - 1)
        scored.append((prior + .20 * role_fit + .45 * name_fit, i))
    ordered = [i for _, i in sorted(scored, key=lambda pair: (-pair[0], pair[1]))]
    distinct, repeated, seen = [], [], set()
    for i in ordered:
        signature = candidates[i]['answer_sha256']
        (repeated if signature in seen else distinct).append(i)
        seen.add(signature)
    return distinct + repeated


