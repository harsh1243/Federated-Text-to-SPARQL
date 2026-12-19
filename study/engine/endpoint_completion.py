"""Optional data-backed endpoint swaps after the existing shortlist is final."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import re
from time import perf_counter

import numpy as np

import s4_rule_grounder as D
from s4_endpoint_index import SAME_AS


VERSION = 'route_completion_1'
TAIL = 8
MAX_SWAPS = 2


@dataclass(frozen=True)
class Route:
    endpoints: tuple
    subject_class: str
    predicate: str
    target_class: str | None
    home: int
    host: int
    target: int | None
    support: int


class IndexedRoutes:
    def __init__(self, index):
        self.by_member = defaultdict(list)
        self.exact = defaultdict(set)
        for kind, vocabulary in (('class', index.class_endpoints),
                                 ('predicate', index.predicate_endpoints)):
            for label, endpoints in vocabulary.items():
                self.exact[kind, D.words(label)].update(endpoints)
        for (node, predicate, host), support in index.route_support.items():
            if support > 0 and index.samples.get((node,predicate,host)):
                self.add(index,node,predicate,host,None,support)
        for (node,predicate,host,target), support in index.edge_support.items():
            if support > 0 and predicate != SAME_AS:
                self.add(index,node,predicate,host,target,support)

    def add(self, index, node, predicate, host, target, support):
        route = self.make(index,node,predicate,host,target,support)
        if route is not None:
            for endpoint in route.endpoints:
                self.by_member[endpoint,route.subject_class,predicate,route.target_class].append(route)

    @staticmethod
    def make(index,node,predicate,host,target,support):
        home, subject_class = index.nodes[node]
        target_home, target_class = index.nodes[target] if target is not None else (None,None)
        endpoints = tuple(sorted({home,host} if target is None else {home,host,target_home}))
        if any(pair in index.conflicts for pair in combinations(endpoints,2)):
            return None
        return Route(endpoints,subject_class,predicate,target_class,home,host,target_home,support)


def mandatory_triples(spec, atoms, scopes):
    """Use only the outer mandatory graph pattern from the existing parse."""
    scoped_variables = set()
    if scopes is not None:
        roots = [g for g in scopes if g.parent is None and g.kind == 'bgp']
        if len(roots) != 1:
            return []
        mandatory = [atom.groups() for atom in roots[0].atoms]
        scoped_variables = {term for group in scopes if group is not roots[0]
                            for atom in group.atoms for term in (atom[1],atom[3])}
    else:
        mandatory = [atom.groups() for atom in atoms]
    classes = defaultdict(set)
    graph = defaultdict(set)
    subject_roles = set()
    occurrences = Counter()
    for subject,predicate,obj in mandatory:
        subject_roles.add(subject)
        if predicate == 'a':
            classes[subject].add(obj)
        elif obj.startswith('?'):
            graph[subject].add(obj)
            graph[obj].add(subject)
            occurrences[obj] += 1
    if not subject_roles:
        return []
    visited = set()
    pending = [min(subject_roles)]
    while pending:
        role = pending.pop()
        if role not in visited:
            visited.add(role)
            pending.extend(graph[role] - visited)
    if not subject_roles <= visited:
        return []
    eligible = []
    for subject,predicate,obj in dict.fromkeys(mandatory):
        if len(classes[subject])!=1 or predicate not in spec['props']:
            continue
        subject_slot = next(iter(classes[subject]))
        if subject_slot not in spec['classes']:
            continue
        if classes[obj]:
            if len(classes[obj])!=1 or subject==obj:
                continue
            target_slot = next(iter(classes[obj]))
            if target_slot not in spec['classes']:
                continue
        else:
            if (obj in subject_roles or obj in spec['entities'] or obj in scoped_variables or occurrences[obj]>1):
                continue
            target_slot = None
        eligible.append((subject,predicate,obj,subject_slot,target_slot))
    return eligible


def ranked_uris(catalog, text):
    scores = catalog.scores(text)
    positions = np.argsort(-scores,kind='stable')[:3]
    return [(catalog.keys[i], rank) for rank,i in enumerate(positions,1) if scores[i]>0]


def exact_protections(index, lookup, spec, question, literals, baseline):
    chosen = set(baseline)
    values = set(spec['entities'].values())
    for text in (question,spec['skeleton']):
        values.update(D.unquote(token) for token in re.findall(D.QUOTED,text))
    values.update(re.findall(rf'(?:[=<>]\s*)({D.NUMBER})(?![\w.])',spec['skeleton']))
    keys = {D.normalized(value) for value in values}
    protected = defaultdict(list)
    for (node,_,endpoint), found in literals.items():
        if any(D.normalized(value) in keys for value in found):
            for ep in {index.nodes[node][0],endpoint} & chosen:
                protected[ep].append('exact_anchor')
    # Match the exact-role vocabulary the baseline selector uses. Keep all
    # originally represented roles, even if the first swap leaves one support.
    roles = [(kind+':'+slot, lookup.exact.get((kind,D.words(slot)),set()))
             for kind, slots in (('class',spec['classes'].values()),('predicate',spec['props'].keys()))
             for slot in slots]
    return protected,[(role,support) for role,support in roles if support & chosen]


def complete_shortlist(index, baseline, scores, question, spec, atoms, scopes,
                       literals, budget, deadline):
    start = perf_counter()
    final = list(baseline)
    trace = dict(version=VERSION, baseline=list(baseline), final=final, swaps=[],
                 protected_positions=[], covered_before=[], covered_after=[])

    def finish(reason):
        trace.update(stop_reason=reason, selector_seconds=perf_counter()-start)
        return (final if trace['swaps'] else baseline), trace

    first = max(budget.seeds,len(final)-TAIL)
    if len(final)<=first or len(final)>budget.seeds+budget.linked or len(set(final))!=len(final):
        return finish('no_eligible_expansion_positions')
    eligible = mandatory_triples(spec,atoms,scopes)
    if not eligible:
        return finish('no_unambiguous_mandatory_atoms')
    lookup = index.endpoint_completion_routes
    keys = {}
    for subject,predicate,obj,subject_slot,target_slot in eligible:
        cls, props = index.catalogs['class'], index.catalogs['predicate']
        left = ranked_uris(cls,subject_slot+' '+spec['classes'][subject_slot])
        predicates = ranked_uris(props,predicate+' '+spec['props'][predicate])
        right = ranked_uris(cls,target_slot+' '+spec['classes'][target_slot]) if target_slot else [(None,1)]
        combinations_ = {(left_uri,predicate_uri,right_uri):1/max(lr,pr,rr)
                         for (left_uri,lr),(predicate_uri,pr),(right_uri,rr) in product(left,predicates,right)
                         if predicate_uri!=SAME_AS}
        if combinations_:
            keys[' '.join((subject,predicate,obj))] = combinations_
    if not keys:
        return finish('no_positive_uri_evidence')
    # A named or quoted value can expose a route with no stored generic sample.
    literal_routes = defaultdict(list)
    for node,predicate,host in literals:
        if index.samples.get((node,predicate,host)) or predicate==SAME_AS:
            continue
        count = index.route_support.get((node,predicate,host),0)
        route = lookup.make(index,node,predicate,host,None,count) if count>0 else None
        if route:
            for endpoint in route.endpoints:
                literal_routes[endpoint,route.subject_class,predicate,None].append(route)

    def routes_for(members):
        routes = defaultdict(dict)
        for atom, signatures in keys.items():
            for signature, confidence in signatures.items():
                for endpoint in sorted(members):
                    key = (endpoint,*signature)
                    for route in (*lookup.by_member.get(key,()),*literal_routes.get(key,())):
                        old = routes[atom].get(route.endpoints)
                        if old is None or confidence>old[0]:
                            routes[atom][route.endpoints] = (confidence,route)
        return routes

    def coverage(routes, members):
        return {atom:max((value for endpoints,value in choices.items()
                          if members.issuperset(endpoints)),default=None,
                         key=lambda value:value[0])
                for atom,choices in routes.items()}

    protected,roles = exact_protections(index,lookup,spec,question,literals,baseline)
    chosen = set(baseline)
    for role,support in roles:
        candidates = support & chosen
        if len(candidates)==1:
            protected[next(iter(candidates))].append(role)
    trace['protected_positions'] = [
        dict(position=i,endpoint=ep,reasons=(['seed'] if i<budget.seeds else [])+protected[ep])
        for i,ep in enumerate(baseline) if i<budget.seeds or ep in protected]
    if all(ep in protected for ep in final[first:]):
        return finish('all_tail_positions_protected')
    inserted = set()
    for step in range(MAX_SWAPS):
        members = set(final)
        routes = routes_for(members)
        before = {atom for atom,value in coverage(routes,members).items() if value}
        if not step:
            trace['covered_before'] = sorted(before)
        trace['covered_after'] = sorted(before)
        incoming = defaultdict(set)
        for atom, choices in routes.items():
            if atom in before:
                continue
            for endpoints in choices:
                absent = set(endpoints)-members
                if len(absent)!=1 or len(endpoints)<2:
                    continue
                ep = next(iter(absent))
                if any(index.neighbors.get(retained,{}).get(ep,0)>0 for retained in endpoints if retained!=ep):
                    incoming[ep].add(endpoints)
        if not incoming:
            return finish('all_supported_atoms_covered' if routes and before==routes.keys()
                          else 'no_partial_data_backed_route')
        best = None
        for new in sorted(incoming):
            if perf_counter()>=deadline:
                return finish('question_deadline')
            # Every newly covered multi-member route was already visible from
            # a retained member. An incoming endpoint can also reveal singletons.
            augmented = {atom:dict(choices) for atom,choices in routes.items()}
            for atom,choices in routes_for({new}).items():
                for endpoints,value in choices.items():
                    if len(endpoints)==1:
                        augmented.setdefault(atom,{})[endpoints] = value
            for position in range(first,len(final)):
                victim = final[position]
                if victim in protected or victim in inserted:
                    continue
                remaining = members-{victim}|{new}
                if not any(remaining.issuperset(route) for route in incoming[new]):
                    continue
                if any(not remaining & support for _,support in roles):
                    continue
                after = {atom:value for atom,value in coverage(augmented,remaining).items() if value}
                gained = sorted(after.keys()-before)
                if not gained or not before<=after.keys():
                    continue
                rank = (-len(gained),-sum(after[atom][0] for atom in gained),-scores.get(new,0),
                        scores.get(victim,0),-position,new,victim)
                if best is None or rank<best[0]:
                    best = rank,position,new,victim,after,gained
        if best is None:
            return finish('no_safe_improving_swap')
        _,position,new,victim,after,gained = best
        final[position] = new
        inserted.add(new)
        trace['covered_after'] = sorted(after)
        trace['swaps'].append(dict(position=position,incoming=new,outgoing=victim,
                                   routes=[dict(atom=atom,confidence=after[atom][0],**vars(after[atom][1]))
                                           for atom in gained]))
    return finish('swap_limit')
