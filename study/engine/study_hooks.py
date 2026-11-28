"""Question-local instrumentation for the single-process study runner."""
from collections import Counter

flags = set()
trace = None


def start(configuration):
    global trace, flags
    flags = set(configuration)
    trace = dict(counts=Counter(), compiled=[], attempted=[], evidence=[], domains={})
    return trace


def enabled(flag):
    return flag in flags


def active():
    return trace is not None


def count(stage, n):
    if active():
        trace['counts'][stage] += n


def compiled(rows):
    count('compiled_queries', len(rows))
    trace['compiled'].extend((row[-2], row[-1]) for row in rows)


def attempt(query, urls, status):
    if active():
        trace['attempted'].append((query, urls, status))
        count('attempted_queries', 1)
        count('retained_queries', int(status == 'nonempty' or
                                      (status == 'empty' and enabled('no_reject'))))


def evidence(catalog):
    if active():
        trace['evidence'].append(catalog)


def domains(stage, planner, choices):
    if active() and enabled('record_domains'):
        # Store per-role sets of reachable class IRIs for retrospective feasibility.
        snapshot = [frozenset(planner.evidence.catalog[a]['class_uri'] for a in aliases)
                    for aliases in choices.values()]
        trace['domains'].setdefault(stage,[]).append(snapshot)
