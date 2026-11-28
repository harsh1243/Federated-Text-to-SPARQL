from collections import Counter
import s4_rule_grounder as D
from s4_endpoint_grounder import EndpointEvidence,label
from s4_final_eval import infer
from s4_final_rank import repair_projection,rerank
from s4_run_endpoint_grounded import ground
from s4_same_parent import SameParentConstraint

class ExpansionIndex:
    """Reuse the frozen endpoint index and change only its shortlist on retry."""
    def __init__(self, index, policy='join'):
        self.index = index
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.index, name)

    def evidence(self, question, spec, limit, expansion, improved=False):
        literals = self.answer_literals(question, spec)
        selected, scores = self.shortlist(question, spec, literals, limit, expansion, improved)
        selected = self.cover_joined_roles(selected, spec, scores, self.endpoints)
        chosen = set(selected)
        outside = set(self.endpoints) - chosen
        support = Counter()
        if self.policy == 'join':
            roles = [D.words(t) for t in (*spec['classes'].values(), *spec['props'].keys())]
            for (node, predicate, route, target), count in self.edge_support.items():
                left, ltype = self.nodes[node]
                right, rtype = self.nodes[target]
                endpoints = {left, route, right}
                missing = endpoints - chosen
                if len(missing) != 1 or not endpoints & chosen:
                    continue
                labels = [D.words(label(t)) for t in (ltype, predicate, rtype)]
                fit = sum(max((len(role & name) / len(role | name) for name in labels if role | name), default=0)
                          for role in roles)
                ep = next(iter(missing))
                support[ep] = max(support[ep], fit * count / self.route_support[node, predicate, route])
        extras = sorted(outside, key=lambda ep: (-support[ep], -scores[ep], ep))[:3]
        return EndpointEvidence(self, selected + extras, literals, question, scores)

def retry_no_answer(item, index, compiler, executor, policy='join'):
    plan = repair_projection(item)
    expanded = ExpansionIndex(index, policy)
    result = ground(plan, expanded, compiler, executor, None, 24, 24, 8, 5, True, True)
    return rerank(plan, result.get('nonempty_candidates', []), index)[:3], result.get('attempts', {})

def predict(item, index, compiler, executor, parents=None):
    """Produce up to three ranked queries. Supply parents only for the optional variant."""
    if index.groups:
        raise ValueError('Global endpoint retrieval requires an ungrouped index')
    if parents is not None:
        compiler = SameParentConstraint(compiler, parents)
    pool, repaired, attempts = infer(item, index, compiler, executor)
    if pool:
        return pool[:3], dict(repair=repaired, attempts=attempts, retried=False)
    pool, retry_attempts = retry_no_answer(item, index, compiler, executor)
    return pool, dict(repair=repaired, attempts=attempts, retried=True, retry_attempts=retry_attempts)
