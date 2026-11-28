import re

TOKEN = re.compile(
    r'''(?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')'''
    r'|(?P<comment>\#[^\n]*)'
    r'|(?P<absolute><[a-z][\w+.-]*:[^>]*>)'
    r'|(?P<source>\bAT\s+(?P<alias>s\d+\.[\w-]+)\s*\{)'
    r'|(?P<term>(?<![\w:]):[\w-]+(?:\.[\w-]+)?)'
    r'|(?P<forbidden>(?<![\w:?])(?:SERVICE|GRAPH|PREFIX|BASE)\b)'
    r'|(?P<open>\{)|(?P<close>\})', re.I)

def _class_name(iri):
    return iri.rsplit('/', 1)[-1]

def _term(iri):
    owner, name = iri.rsplit('#', 1)
    return f':{_class_name(owner)}.{name}'
