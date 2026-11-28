import re

def parse_llm_a(text):
    """The skeleton's triples, the slot roles, the SELECT vars.

    Reuses the 3-KG parser's contract (`constraint_solver.parse_llm_a`):
    the JSON block gives the properties / classes / entities, the SPARQL
    block gives the triples and the projected variables.
    """
    body = text
    parsed_json = {}
    if '```' in text:
        for part in reversed(text.split('```')):
            t = part.strip()
            if t.startswith('json'):
                t = t[4:]
            t = t.strip()
            if t.startswith('{'):
                import json as _json
                parsed_json = _json.loads(t)
                break
    skeleton = ''
    if '```' in text:
        for part in text.split('```'):
            t = part.strip()
            if t.lower().startswith('sparql'):
                skeleton = t[6:].strip()
    props = parsed_json.get('properties', {}) or {}
    classes = parsed_json.get('classes', {}) or {}
    entities = parsed_json.get('entities', {}) or {}

    inner = skeleton[skeleton.find('{') + 1:skeleton.rfind('}')] \
        if '{' in skeleton else skeleton
    triples = []
    for line in inner.splitlines():
        parts = R_line(line)
        if parts is None:
            continue
        s, p, o = parts
        if p == 'a':
            triples.append({'s': s, 'p': 'a', 'o': o, 'kind': 'class',
                            'slot': o})
        else:
            triples.append({'s': s, 'p': p, 'o': o, 'kind': 'prop',
                            'slot': p})

    select_vars = []
    m = re.search(r'SELECT\s+(.*?)\s+WHERE', skeleton, re.S | re.I)
    select_clause = ''
    if m:
        select_clause = ' '.join(m.group(1).split())
        head = re.sub(r'\bDISTINCT\b', '', m.group(1), flags=re.I)
        head = re.sub(r'\(\s*[^)]*?as\s+(\?[A-Za-z0-9_]+)\s*\)',
                      r'\1', head, flags=re.I)
        for v in re.findall(r'\?[A-Za-z0-9_]+', head):
            if v not in select_vars:
                select_vars.append(v)

    # the trailing clauses the skeleton carries (GROUP BY / ORDER BY / LIMIT)
    modifiers = ''
    mm = re.search(r'(GROUP\s+BY.*|ORDER\s+BY.*|LIMIT\s+\d+)\s*$',
                   skeleton, re.I | re.S)
    if mm:
        modifiers = ' '.join(mm.group(1).split())

    return {'triples': triples, 'props': props, 'classes': classes,
            'entities': entities, 'select_vars': select_vars,
            'select_clause': select_clause,
            'modifiers': modifiers, 'skeleton': skeleton}

_SPARQL_KEYWORDS = (
    'filter', 'bind', 'values', 'optional', 'union', 'minus', 'graph',
    'service', 'group', 'order', 'having', 'limit', 'offset', 'select',
    'construct', 'ask', 'describe', 'prefix', 'base',
)

def R_line(line):
    """Split a skeleton line into (s, p, o) if it is a triple pattern."""
    line = line.strip()
    if not line or line.startswith('#') or line.startswith('}'):
        return None
    if line.endswith('.'):
        line = line[:-1].strip()
    low = line.lower()
    for kw in _SPARQL_KEYWORDS:
        if low.startswith(kw + '(') or low.startswith(kw + ' '):
            return None
    parts = line.split()
    if len(parts) != 3:
        return None
    s, p, o = parts
    if not (p.startswith('?') or p == 'a'
            or (p.startswith('<') and p.endswith('>'))):
        return None
    if not (s.startswith('?') or (s.startswith('<') and s.endswith('>'))):
        return None
    return s, p, o
