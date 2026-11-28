import re
import s4_grounded as G
import s4_endpoint_index as P

VAR = r'\?[A-Za-z_][A-Za-z_0-9]*'

CLASS = r':[\w-]+'

PROP = CLASS + r'\.[\w-]+'

LITERAL = (r'''(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')'''
           r'(?:@[A-Za-z][\w-]*|\^\^xsd:[A-Za-z][\w-]*)?'
           r'|[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?|true|false')

TRIPLE = re.compile(rf'\s*({VAR})\s+(a|{PROP})\s+({VAR}|{CLASS}|{LITERAL})\s*\.', re.I)

def _place_pattern(subject, predicate, obj, table):
    if predicate.lower() == 'a':
        if obj != table['class_term']:
            raise ValueError(f'This table has type {table["class_term"]}')
        uri, urls = P.RDF_TYPE, table['class_urls']
        obj = f'<{table["class_uri"]}>'
    else:
        route = table['routes'].get(predicate)
        if not route or obj.startswith(':'):
            raise ValueError(f'Invalid property or object for this logical table: {predicate} {obj}')
        uri, urls = route
    pattern = f'{subject} <{uri}> {obj} .'
    branches = [f'SERVICE <{url}> {{ {pattern} }}' for url in urls]
    if len(branches) == 1:
        return branches[0], urls
    variables = [subject]
    if obj.startswith('?') and obj != subject:
        variables.append(obj)
    union = ' UNION '.join('{ ' + branch + ' }' for branch in branches)
    return '{ SELECT DISTINCT ' + ' '.join(variables) + ' WHERE { ' + union + ' } }', urls

def _block(body, table):
    parts = []
    endpoints = set()
    pos = 0
    while body[pos:].strip():
        match = TRIPLE.match(body, pos)
        if not match:
            raise ValueError('AT blocks require explicit period-terminated triple patterns')
        sparql, urls = _place_pattern(*match.groups(), table)
        parts.append(sparql)
        endpoints.update(urls)
        pos = match.end()
    if not parts:
        raise ValueError('Empty logical table block')
    return '\n'.join(parts), endpoints

def compile_template(template, catalog):
    if not re.match(r'^\s*SELECT\b', template, re.I):
        raise ValueError('Grounded plan must start with SELECT')
    output = []
    endpoints = set()
    pos = 0
    tokens = iter(G.TOKEN.finditer(template))
    for token in tokens:
        output.append(template[pos:token.start()])
        pos = token.end()
        if token['source']:
            alias = token['alias']
            if alias not in catalog:
                raise ValueError(f'Unknown logical table {alias}')
            end = next((part for part in tokens if part['open'] or part['close'] or part['source']), None)
            if end is None or not end['close']:
                raise ValueError('Unclosed or nested AT block')
            sparql, urls = _block(template[pos:end.start()], catalog[alias])
            output.append(sparql)
            endpoints.update(urls)
            pos = end.end()
        elif token['absolute'] or token['forbidden'] or token['term']:
            raise ValueError(f'Invalid use of physical syntax outside AT: {token.group()}')
        else:
            output.append(token.group())
    if not endpoints:
        raise ValueError('Grounded plan selected no endpoints')
    output.append(template[pos:])
    query = ''.join(output)
    if re.search(r'\bxsd:[A-Za-z]', query):
        query = 'PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n' + query
    return query, sorted(endpoints)
