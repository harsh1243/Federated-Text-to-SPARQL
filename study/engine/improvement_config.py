"""Versioned feature switches and search budgets."""

from dataclasses import dataclass


FEATURES = frozenset(('joint_options', 'adaptive_retry', 'full_pool_rerank',
                      'adaptive_retrieval', 'soft_parent', 'entity_aware', 'scope_aware'))
CONFIGS = {'improved_v1': FEATURES, **{name: frozenset((name,)) for name in sorted(FEATURES)},
           **{f'improved_without_{name}': FEATURES - {name} for name in sorted(FEATURES)}}


@dataclass(frozen=True)
class Budget:
    seeds: int = 24
    linked: int = 24
    names: int = 8
    fields: int = 3
    paths: int = 2
    beam: int = 40
    assignments: int = 22
    variants: int = 8
    templates: int = 128
    executions: int = 8


FAST = Budget()
RETRY = Budget(seeds=36, linked=28, names=16, fields=5, paths=4,
               beam=56, assignments=30, variants=12, executions=6)
MAX_QUERY_SECONDS = 15
MAX_QUESTION_SECONDS = 55
