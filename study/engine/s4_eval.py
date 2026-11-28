import re

SERVICE_BLOCK = re.compile(r'SERVICE\s+<([^>]+)>\s*\{', re.I)

def rewrite(sparql):
    return SERVICE_BLOCK.sub(lambda m: 'GRAPH <%s> {' % m.group(1), sparql)

def gold_shards(e):
    return list(set(SERVICE_BLOCK.findall(e.get('federated_sparql') or '')))
