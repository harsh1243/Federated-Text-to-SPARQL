"""Structured logical edits, candidate explanations and routing for assisted evaluation."""
import hashlib
import json
import re

from pyoxigraph import Store

import s4_rule_grounder as D
from s4_endpoint_index import RDF_TYPE
from s4_final_rank import ATOM, repair_projection
from hybrid_rerank import requested_names, name_tokens


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def logical(item):
    spec, _ = D.parse(repair_projection(item).get('llm_a') or '')
    return dict(sparql=spec['skeleton'], classes=dict(spec['classes']),
                properties=dict(spec['props']), entities=dict(spec['entities']))


def envelope(item, plan):
    slots = {k: plan[k] for k in ('classes', 'properties', 'entities')}
    fence = chr(96)*3
    return dict(item, llm_a=f"{fence}sparql\n{plan['sparql']}\n{fence}\n{fence}json\n{json.dumps(slots)}\n{fence}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def string(value, limit=800):
    require(isinstance(value, str) and 0 < len(value.strip()) <= limit, 'Expected bounded nonempty text')
    return value.strip()


def variable(value):
    require(isinstance(value, str) and re.fullmatch(D.VAR, value), 'Invalid slot variable')
    return value


def mask(text):
    return re.sub(D.QUOTED, '""', text)


def edit_plan(item, edits):
    plan = logical(item)
    query = plan['sparql']
    require(isinstance(edits, list) and len(edits) <= 12, 'At most twelve edits per revision')
    for edit in edits:
        op = edit['op']
        replacement = edit.get('value', '')
        if op in ('class', 'predicate', 'entity'):
            key = {'class':'classes', 'predicate':'properties', 'entity':'entities'}[op]
            plan[key][variable(edit['target'])] = string(replacement)
            continue
        if op == 'projection':
            value = string(replacement)
            require(not re.search(r'[{}]|\b(?:SELECT|WHERE)\b', mask(value), re.I), 'Invalid projection edit')
            m = re.match(r'(\s*SELECT\s+).*?(\s+WHERE\b)', query, re.I | re.S)
            require(m, 'Missing outer projection')
            query = m[1]+value+m[2]+query[m.end():]
        elif op in ('triple', 'filter'):
            target = edit.get('target', '')
            actual = [m[0] for m in D.triple_matches(query)] if op=='triple' else [
                s.strip() for s in query.splitlines() if s.lstrip().upper().startswith('FILTER')]
            if target:
                require(target in actual and query.count(target)==1, 'Ambiguous or unknown original clause')
            if replacement:
                value = string(replacement)
                if op=='triple':
                    require(D.TRIPLE.fullmatch(value), 'Expected one period-terminated logical triple')
                else:
                    require(re.fullmatch(r'FILTER\s*(?:\(.*\)|(?:NOT\s+)?EXISTS\s*\{.*\})', mask(value), re.I|re.S),
                            'Expected one filter or existence test')
            else:
                require(target, 'Missing clause to remove')
                value = ''
            if target:
                query = query.replace(target, value, 1)
            else:
                end = query.rfind('}')
                require(end>=0, 'Missing outer group')
                query = query[:end]+'\n'+value+'\n'+query[end:]
        elif op=='modifiers':
            end = query.rfind('}')
            require(end>=0 and isinstance(replacement,str) and len(replacement)<=800, 'Invalid modifiers')
            require(not replacement or re.match(r'^(GROUP BY|HAVING|ORDER BY|LIMIT|OFFSET)\b',
                                                replacement.strip(),re.I), 'Invalid modifier edit')
            query = query[:end+1]+'\n'+replacement
        else:
            raise ValueError('Unknown edit operation')
    clean = mask(query)
    require('\\' not in clean and re.match(r'^\s*SELECT\b',clean,re.I) and not re.search(
        r'<[^<>\s]+>|\b(?:SERVICE|GRAPH|FROM|VALUES|PREFIX|BASE|LOAD|INSERT|DELETE)\b|\w+:\w+',clean,re.I),
        'Expected schema-independent local SELECT')
    atoms = D.triple_matches(query)
    require(atoms, 'Revised plan has no supported triples')
    body_vars = set()
    for atom in atoms:
        subj, pred, obj = atom.groups()
        body_vars.add(subj)
        if pred=='a':
            require(obj in plan['classes'], 'Missing class slot')
        else:
            require(pred in plan['properties'], 'Missing predicate slot')
            if obj.startswith('?'):
                body_vars.add(obj)
    aliases=set(re.findall(r'\bAS\s+('+D.VAR+r')',clean,re.I))
    outside=query
    for atom in reversed(atoms):
        outside=outside[:atom.start()]+' '+outside[atom.end():]
    require(set(re.findall(D.VAR,mask(outside))) <= body_vars|aliases, 'Unbound variable')
    head=re.split(r'\bWHERE\b',clean,maxsplit=1,flags=re.I)[0]
    require(set(re.findall(D.VAR,head)) <= body_vars|aliases, 'Projection contains unbound values')
    active={'classes':{a[3] for a in atoms if a[2]=='a'},
            'properties':{a[2] for a in atoms if a[2]!='a'},'entities':body_vars}
    for key, used in active.items():
        plan[key]={v:desc for v,desc in plan[key].items() if v in used}
    for e in edits:
        if e['op'] in ('class','predicate','entity'):
            require(e['target'] in active[{'class':'classes','predicate':'properties','entity':'entities'}[e['op']]],
                    'Edited slot is unused')
    # Parse against an empty local graph. Schema slots in predicate/class positions are SPARQL variables.
    try:
        Store().query(query)
    except (SyntaxError, ValueError) as exc:
        raise ValueError('Invalid revised SPARQL syntax') from exc
    plan['sparql'] = query
    return plan


def facts(candidate):
    query=candidate['sparql']
    head=re.split(r'\bWHERE\b',query,maxsplit=1,flags=re.I)[0].strip()
    facts={'projection':head}
    bindings={}
    for ep,subj,pred,obj in ATOM.findall(query):
        if pred==RDF_TYPE:
            bindings.setdefault(subj,set()).add(obj.strip('<>'))
    triples=set()
    for ep,subj,pred,obj in ATOM.findall(query):
        triples.add((subj,pred,obj,ep))
    for i,(subj,pred,obj,ep) in enumerate(sorted(triples)):
        facts[f'triple{i}']=dict(subject=subj, predicate=pred, object=obj, endpoint=ep,
                                 subject_types=sorted(bindings.get(subj,())), object_types=sorted(bindings.get(obj,())))
    for i,line in enumerate(query.splitlines()):
        if re.search(r'\b(?:FILTER|HAVING|GROUP BY|ORDER BY|LIMIT|OFFSET|MINUS|EXISTS)\b',mask(line),re.I):
            facts[f'clause{i}']=line.strip()
    return facts


def meaning(f):
    # Ignore endpoint substitutions alone. Preserve the directed predicate, variables and types.
    return frozenset(json.dumps({k:v for k,v in val.items() if k!='endpoint'},sort_keys=True)
                     if isinstance(val,dict) else ' '.join(val.split()) for val in f.values())


def triggers(item, candidates):
    if not candidates:
        return ['empty_pool']
    top=candidates[0]['sparql']
    reasons=[]
    question=item['question']
    for wording,operator in [(r'\b(how many|number of)\b',r'\bCOUNT\b'),
                             (r'\baverage\b',r'\bAVG\b'),
                             (r'\b(at least|more than|less than|before|after)\b',r'\b(FILTER|HAVING)\b'),
                             (r'\b(without|excluding|except)\b',r'\b(NOT|MINUS)\b|!=')]:
        if re.search(wording,question,re.I) and not re.search(operator,mask(top),re.I):
            reasons.append('check_question_phrase: '+re.search(wording,question,re.I)[0])
    spec,_=D.parse(repair_projection(item).get('llm_a') or '')
    expected_head=re.split(r'\bWHERE\b',spec['skeleton'],maxsplit=1,flags=re.I)[0]
    actual_head=re.split(r'\bWHERE\b',top,maxsplit=1,flags=re.I)[0]
    if set(re.findall(D.VAR,expected_head))-set(re.findall(D.VAR,actual_head)):
        reasons.append('check_missing_projected_binding')
    expected=requested_names(question,spec)
    literals={name_tokens(D.unquote(v)) for v in re.findall(D.QUOTED,top)}
    if expected-literals:
        reasons.append('unconfirmed_named_binding')
    if len({meaning(facts(c)) for c in candidates})>1:
        reasons.append('different_candidate_interpretations')
    return reasons


def distinct_answers(pool, first=None):
    order=([first] if first is not None else [])+[i for i in range(len(pool)) if i!=first]
    seen=set()
    unique, rest=[],[]
    for i in order:
        sig=pool[i]['answer_sha256']
        (rest if sig in seen else unique).append(i)
        seen.add(sig)
    return (unique+rest)[:3]
