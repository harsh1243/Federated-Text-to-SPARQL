"""Canonical answer rows and macro-ready execution metrics for both benchmarks."""

from collections import Counter
from decimal import Decimal, InvalidOperation
import hashlib
import json

from pyoxigraph import BlankNode, Literal, NamedNode


XSD = 'http://www.w3.org/2001/XMLSchema#'
NUMERIC = {XSD + name for name in (
    'decimal', 'double', 'float', 'integer', 'long', 'int', 'short', 'byte',
    'nonPositiveInteger', 'negativeInteger', 'nonNegativeInteger', 'positiveInteger',
    'unsignedLong', 'unsignedInt', 'unsignedShort', 'unsignedByte')}


def literal(value, datatype=None, language=None):
    if datatype in NUMERIC:
        try:
            number = Decimal(value)
            if number.is_finite():
                if number == 0:
                    return ('number', '0')
                sign, digits, exponent = number.as_tuple()
                coefficient = ''.join(map(str, digits))
                compact = coefficient.rstrip('0')
                return ('number', f'{"-" if sign else ""}{compact}e{exponent+len(coefficient)-len(compact)}')
        except InvalidOperation:
            pass
    return ('literal', value, (language or '').lower(), datatype or XSD + 'string')


def term(value):
    if value is None:
        return ('unbound',)
    if isinstance(value, Literal):
        return literal(value.value, value.datatype.value, value.language)
    if isinstance(value, NamedNode):
        return ('uri', value.value)
    if isinstance(value, BlankNode):
        return ('bnode', value.value)
    return ('triple', str(value))


def row_key(values):
    # Both benchmark protocols compare row values independently of output variable names.
    packed = json.dumps(sorted(values), ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(packed).hexdigest()


def read_fkg_reference(path):
    result = json.loads(path.read_bytes())['results']
    counts = Counter()
    for row in result['rows']:
        values = []
        for column in result['vars']:
            cell = row.get(column)
            if cell is None:
                value = ('unbound',)
            elif cell['type'] in ('uri', 'bnode'):
                value = (cell['type'], cell['value'])
            else:
                value = literal(cell['value'], cell.get('datatype'), cell.get('xml:lang'))
            values.append(value)
        counts[row_key(values)] += 1
    return counts


def metrics(answer, gold):
    if not gold:
        raise ValueError('This cohort requires a nonempty reference')
    common = (answer & gold).total()
    return dict(exact=answer == gold, f1=2 * common / (answer.total() + gold.total()),
                overlap=common, predicted=answer.total())
