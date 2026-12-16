"""Restricted logical plan IR that keeps original SPARQL group and expression spans."""

from collections import defaultdict
from dataclasses import dataclass, field
import re

from compiler import LITERAL
import s4_grounded as G
import s4_rule_grounder as D
from improved_grounding import k_best, OptionGrounder
from s4_solver import parse_llm_a


OPERATORS = re.compile(r'\b(?:OPTIONAL|UNION|MINUS|(?:NOT\s+)?EXISTS)\s*$', re.I)
ATOM = re.compile(rf'(?<![\w?])({D.VAR})\s+(a|{D.VAR})\s+({D.VAR}|{LITERAL})\s*(?:\.|(?=\}}))')


class UnsupportedPlan(ValueError):
    """A plan could not be grounded without guessing at its semantics."""


@dataclass
class Group:
    parent: int | None
    kind: str
    opening: int
    closing: int = 0
    atoms: list = field(default_factory=list)


def plan_groups(raw):
    """Validate slot roles and map triple spans to their innermost graph group."""
    try:
        spec = parse_llm_a(raw)
    except (ValueError, AttributeError, TypeError) as error:
        raise UnsupportedPlan('invalid plan envelope') from error
    text = spec['skeleton']
    if not re.match(r'^\s*SELECT\b', text, re.I):
        raise UnsupportedPlan('the planner contract requires SELECT')
    groups, stack = [], []
    protected = []
    last = 0
    for token in G.TOKEN.finditer(text):
        if token['string'] or token['comment']:
            protected.append((token.start(), token.end()))
            continue
        if token['source'] or token['absolute'] or token['forbidden'] or token['term']:
            raise UnsupportedPlan('physical syntax in the logical plan')
        if token['open']:
            keyword = OPERATORS.search(text[last:token.start()])
            kind = re.sub(r'\s+', '_', keyword[0].strip().lower()) if keyword else 'bgp'
            if re.match(r'\s*SELECT\b', text[token.end():], re.I):
                kind = 'subquery'
            groups.append(Group(stack[-1] if stack else None, kind, token.start()))
            stack.append(len(groups) - 1)
            last = token.end()
        elif token['close']:
            if not stack:
                raise UnsupportedPlan('unbalanced braces')
            groups[stack.pop()].closing = token.start()
            last = token.end()
    if stack or not groups:
        raise UnsupportedPlan('unbalanced or missing graph groups')
    instances = set()
    used_props, used_classes = set(), set()
    for atom in ATOM.finditer(text):
        if any(start <= atom.start() < end for start, end in protected):
            continue
        scope = next((g for g in reversed(groups) if g.opening < atom.start() < g.closing), None)
        if scope is None:
            raise UnsupportedPlan('triple outside a graph group')
        subject, predicate, obj = atom.groups()
        instances.add(subject)
        if predicate == 'a':
            used_classes.add(obj)
        else:
            used_props.add(predicate)
            if obj.startswith('?'):
                instances.add(obj)
        scope.atoms.append(atom)
    schema_slots = used_props | used_classes
    if (used_props != set(spec['props']) or used_classes != set(spec['classes']) or
            used_props & used_classes or schema_slots & instances or
            set(spec['entities']) & schema_slots):
        raise UnsupportedPlan('inconsistent or ungroundable schema slots')
    if not any(g.atoms for g in groups):
        raise UnsupportedPlan('no groundable triples')
    # Preserve shared SPARQL identifiers in the rendered query. The lexical grouping
    # stops type hints at SELECT scope boundaries, so private subquery variables
    # with the same spelling as an outer variable never share assignments.
    return spec, groups


def has_scopes(text):
    safe = G.TOKEN.sub(lambda m: ' ' if m['string'] or m['comment'] else m[0], text)
    return (len(re.findall(r'\bSELECT\b', safe, re.I)) > 1 or
            bool(re.search(r'\b(?:OPTIONAL|UNION|MINUS|EXISTS)\b', safe, re.I)))


def scoped_proposals(spec, groups, evidence, question, budget, joint):
    alternatives = []
    group_types = []
    group_anchors = []
    for i, group in enumerate(groups):
        inherit = group.parent is not None and group.kind != 'subquery'
        hints = dict(group_types[group.parent]) if inherit else {}
        anchors = set(group_anchors[group.parent]) if inherit else set()
        declared = defaultdict(set)
        for atom in group.atoms:
            if atom[2] == 'a':
                declared[atom[1]].add(atom[3])
        if any(len(types) > 1 for types in declared.values()):
            raise UnsupportedPlan('multiple class slots for one role in a group')
        types = {v: spec['classes'][next(iter(slots))] for v, slots in declared.items()}
        group_types.append({**hints, **types})
        local_slots = {word for atom in group.atoms for word in atom.groups()}
        mentions = {v: name for v, name in spec['entities'].items() if v in local_slots and v not in anchors}
        group_anchors.append(anchors | set(mentions))
        if not group.atoms:
            continue
        sub = dict(spec, entities=mentions)
        solver = OptionGrounder(sub, group.atoms, evidence, question, budget, joint=joint,
                                preserve=True, type_hints=hints, namespace=f's{i}_')
        # Retain a bounded pool of physical realizations per logical group.
        choices = {}
        for base, delta, assignment, selected, options in solver.selections():
            fragments = tuple(solver.render(assignment, selected, fragments=True))
            score = base + delta
            previous = choices.get(fragments)
            if previous is None or score > previous[0]:
                info = solver.details(assignment, selected, options)
                info.update(group=i, kind=group.kind, beam_score=base, variant_delta=delta)
                choices[fragments] = score, fragments, info
        if not choices:
            raise UnsupportedPlan(f'unknown placement for {group.kind} group {i}')
        top = sorted(choices.values(), key=lambda row: -row[0])[:budget.variants]
        alternatives.append([(score, (group.atoms, fragments, info)) for score, fragments, info in top])
    total = sum(len(group.atoms) for group in groups)
    best = sum(options[0][0] for options in alternatives)
    def consistent(selected):
        resolved = {}
        for _, _, info in selected:
            for entry in info['bindings'].values():
                slot, path = entry['slot'], entry['path']
                if resolved.setdefault(slot, path) != path:
                    return False
        return True
    for delta, selected in k_best(alternatives, budget.templates, consistent if joint else lambda _: True):
        edits = [(atom.start(), atom.end(), fragment) for atoms, fragments, _ in selected
                 for atom, fragment in zip(atoms, fragments)]
        body = spec['skeleton']
        for start, end, fragment in sorted(edits, reverse=True):
            body = body[:start] + '\n' + fragment + '\n' + body[end:]
        yield (best + delta) / total, body, [info for _, _, info in selected]
