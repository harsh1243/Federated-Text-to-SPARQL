"""Deterministic planning after frozen LLM-A outputs."""

from collections import Counter
from dataclasses import replace
import re
from time import perf_counter

import s4_rule_grounder as D
import s4_grounded as G
import study_hooks as H
from hybrid_rerank import grounding_fit, requested_names
from hybrid_retrieval import HybridEvidence
from improvement_config import FAST, RETRY, MAX_QUERY_SECONDS, MAX_QUESTION_SECONDS
from improved_grounding import OptionEvidence, OptionGrounder, retrieve
from logical_scopes import has_scopes, plan_groups, scoped_proposals, UnsupportedPlan
from s4_final_rank import evidence_score, repair_projection
from s4_final_retrieval import ExpansionIndex
from s4_run_endpoint_grounded import answer_signature


def confidence(pool, challenge=False):
    """Choose an extra pass from inference evidence. Never inspect reference answers."""
    usable = [candidate for candidate in pool if candidate['status'] == 'nonempty']
    if not usable:
        return 'no_nonempty_candidate'
    first = usable[0]
    features = first['ranking_features']
    if features['requested_name_count'] and features['name_fit'] < 1:
        return 'weak_anchor'
    if features['role_fit'] < .30 and (challenge or features['structural_fit'] < .30):
        return 'weak_grounding'
    if any(other['answer_sha256'] != first['answer_sha256'] and
           first['ranking_score'] - other['ranking_score'] <= .045 for other in usable[1:]):
        return 'conflicting_answers'
    return None


def affinity(endpoints, parents, details):
    groups = {parents.get(ep) for ep in endpoints}
    if len(endpoints) < 2 or len(groups) != 1 or None in groups:
        return 0.
    # Reward locality only when a grounded relation actually links roles.
    return .035 if any(len(group['roles']) > 1 for group in details) else 0.


def watchdog_call(executor, query, endpoints, deadline, cap=MAX_QUERY_SECONDS):
    remaining = deadline - perf_counter()
    if remaining <= 0:
        return 'budget_exhausted', 0, None
    previous = executor.timeout
    executor.timeout = min(remaining, previous, cap)
    try:
        return executor.evaluate(query, endpoints)
    finally:
        executor.timeout = previous


def witness_query(sparql):
    """Probe the mandatory WHERE group for plain positive SELECT plans."""
    if has_scopes(sparql):
        return None
    where = re.search(r'\bWHERE\s*\{', sparql, re.I)
    if not where:
        return None
    start = where.end() - 1
    depth = 0
    for token in G.TOKEN.finditer(sparql, start):
        if token['open']:
            depth += 1
        elif token['close']:
            depth -= 1
            if not depth:
                prefix = re.split(r'\bSELECT\b', sparql[:start], maxsplit=1, flags=re.I)[0]
                return prefix + 'SELECT (1 AS ?_witness) WHERE ' + sparql[start:token.end()] + ' LIMIT 1'
    return None


def binding_key(details, endpoints):
    return (tuple((group.get('group', 0), tuple(group['roles'].items()), tuple(
        (position, slot['path'], slot['bound']) for position, slot in group['bindings'].items()))
                  for group in details), tuple(endpoints))


def execution_order(compiled):
    """Give alternative bindings a chance without pushing down the strongest proposal."""
    used = Counter()
    while compiled:
        eligible = range(len(compiled))
        if not used and any('variant' in candidate for candidate in compiled):
            original = [j for j in eligible if compiled[j].get('variant') == 'original']
            eligible = original or eligible
        i = max(eligible, key=lambda j: compiled[j]['quality'] -
                .055 * min(3, used[compiled[j]['placement']]))
        candidate = compiled.pop(i)
        used[candidate['placement']] += 1
        yield candidate


def details_for_slots(details, catalog, spec):
    for group in details:
        for rec in group['bindings'].values():
            slot = rec['slot']
            hint = slot + ' ' + spec['props'].get(slot, '')
            if not hasattr(catalog, 'features'):
                continue
            scored = [(catalog.score(hint, uri), uri) for uri, _ in rec['path']]
            if scored:
                rec['retrieval'] = catalog.features(hint, max(scored)[1])


def rank_pool(pool, policy=None):
    """Stable, replayable reranking. The callback may supply an independently fit ranker."""
    ordered = sorted(pool, key=lambda row: (-(policy(row['ranking_features']) if policy else
                                             row['ranking_score']), row['attempt_rank']))
    distinct, repeated, answers = [], [], set()
    for row in ordered:
        signature = row['answer_sha256']
        (repeated if signature in answers else distinct).append(row)
        answers.add(signature)
    return distinct + repeated


def proposal_rows(item, spec, atoms, scopes, observed, index, budget, flags):
    joint = 'joint_options' in flags
    ev = (OptionEvidence if joint or scopes or budget.paths > FAST.paths else HybridEvidence)(
        observed, index, spec, atoms)
    if 'v2_fit' in flags:
        ev.v2_fit = True
    if scopes:
        for quality, template, details in scoped_proposals(spec, scopes, ev, item['question'], budget, joint):
            yield quality, template, details
        return
    variants = [(spec, atoms, False)]
    folded = D.collapse_literal_entities(spec, atoms, ev)
    if folded:
        variants.append((*folded, True))
    for variant, patterns, is_folded in variants:
        solver = OptionGrounder(variant, patterns, ev, item['question'], budget, joint=joint)
        for base, delta, assignment, choices, alternatives in solver.selections():
            quality = (base + delta) / len(patterns) + .075 * is_folded
            details = solver.details(assignment, choices, alternatives)
            details.update(beam_score=base, variant_delta=delta, folded=is_folded)
            yield quality, solver.render(assignment, choices), [details]


def compile_pass(item, spec, atoms, scopes, observed, index, budget, flags, compiler,
                 parents, seen, attempts, diagnostics):
    if flags.intersection({'v2_projection', 'v2_fit'}):
        from grounding_v2 import proposals as v2_rows
        source = v2_rows(proposal_rows, item, spec, atoms, scopes, observed, index,
                         budget, flags, diagnostics)
    else:
        source = ((quality, template, provenance, spec, atoms, 'original', {}, 0.)
                  for quality, template, provenance in
                  proposal_rows(item, spec, atoms, scopes, observed, index, budget, flags))
    proposals = sorted(source, key=lambda row: -row[0])
    v2 = bool(flags.intersection({'v2_projection', 'v2_fit'}))
    if v2 and proposals:
        first_original = next((j for j, proposal in enumerate(proposals) if proposal[5] == 'original'), None)
        if first_original is not None:
            proposals.insert(0, proposals.pop(first_original))
    H.count('rendered_templates', len(proposals))
    diagnostics['rendered'] = len(proposals)
    compiled, query_seen = [], set()
    reserved = set()
    for quality, template, details, candidate_spec, patterns, variant, channels, adjustment in proposals:
        if v2 and variant != 'original' and variant in reserved:
            continue
        slots = candidate_spec['classes'].keys() | candidate_spec['props'].keys()
        if slots.intersection(re.findall(D.VAR, template)):
            attempts['unbound_slots'] += 1
            continue
        try:
            query, endpoints = compiler(template, observed.catalog)
        except ValueError as error:
            attempts['compile_error'] += 1
            if v2:
                reasons = diagnostics.setdefault('compiler_rejections', {})
                if len(reasons) < 8 or str(error) in reasons:
                    reasons[str(error)] = reasons.get(str(error), 0) + 1
            continue
        if query in seen or query in query_seen:
            continue
        if set(endpoints) - index.ids_by_url.keys():
            attempts['unregistered_source'] += 1
            continue
        query_seen.add(query)
        parent_hint = affinity(endpoints, parents, details)
        placement = tuple((g.get('group', 0), tuple(g['roles'].items())) for g in details), tuple(endpoints)
        compiled.append(dict(quality=quality + parent_hint, sparql=query, endpoints=endpoints,
                             parent_hint=parent_hint, placement=placement, provenance=details,
                             compiled_rank=len(compiled) + 1))
        if v2:
            compiled[-1].update(variant=variant, schema_fit=channels, variant_adjustment=adjustment,
                                _spec=candidate_spec, _atoms=patterns)
            reserved.add(variant)
        if len(compiled) == budget.templates:
            break
    diagnostics['compiled'] = len(compiled)
    diagnostics['compiled_cap_reached'] = len(compiled) == budget.templates
    if H.active():
        H.compiled([(c['sparql'], c['endpoints']) for c in compiled])
    return compiled


def candidate_features(item, spec, atoms, index, candidate, names):
    query, details = candidate['sparql'], candidate['provenance']
    semantic, fidelity = grounding_fit(query, spec, atoms, names, index.catalogs)
    fits, margins, hops, anchors = [], [], [], []
    properties = index.catalogs['predicate']
    for group in details:
        anchors.extend(value for values in group['anchors'].values() for value in values if value is not None)
        for binding in group['bindings'].values():
            slot = binding['slot']
            path = binding['path']
            hints = slot + ' ' + spec['props'].get(slot, '')
            fits.append(max((properties.score(hints, uri) for uri, _ in path), default=0.))
            if binding['margin'] is not None:
                margins.append(binding['margin'])
            hops.append(max(0, len(path) - 1))
    structural = evidence_score(query, spec, atoms, index)
    return dict(role_fit=semantic, name_fit=fidelity, requested_name_count=len(names),
                exact_bound_count=len(set(anchors)),
                structural_fit=structural, slot_fit_min=min(fits, default=0.),
                slot_fit_mean=sum(fits) / max(1, len(fits)),
                margin_min=min(margins, default=None), extra_hops=sum(hops),
                witness=candidate['witness'], parent_hint=candidate['parent_hint'],
                proposal_quality=candidate['quality'], compiled_rank=candidate['compiled_rank'])


def predict_improved(item, index, compiler, executor, flags, parents=None, *,
                     matched=False, require_nonempty=False, measure_selector=False):
    """Run the solver and return ranked output, attempt counts, and replayable diagnostics."""
    attempts, diagnostics = Counter(), dict(passes=[], outcomes=[])
    pool, seen = [], set()
    details = []
    parents = parents if parents and 'soft_parent' in flags else {}
    started = perf_counter()
    deadline = started + MAX_QUESTION_SECONDS
    try:
        item = repair_projection(item)
        spec, atoms = D.parse(item.get('llm_a') or '')
        if any(not isinstance(spec[group], dict) or any(not isinstance(value, str)
               for value in spec[group].values()) for group in ('classes', 'props', 'entities')):
            raise UnsupportedPlan('slot descriptions must be strings')
        if not atoms:
            raise UnsupportedPlan('no groundable triples')
        scopes = None
        if 'scope_aware' in flags and has_scopes(spec['skeleton']):
            spec, scopes = plan_groups(item['llm_a'])
            atoms = sorted((m for g in scopes for m in g.atoms), key=lambda m: m.start())
        # All requests, including the legacy-shaped simple path, retain source allowlisting.
        if any(m['source'] or m['forbidden'] or m['absolute'] or m['term']
               for m in G.TOKEN.finditer(spec['skeleton'])):
            raise UnsupportedPlan('physical syntax in the logical plan')
    except (ValueError, AttributeError, TypeError) as error:
        diagnostics['plan_status'] = 'unsupported_plan'
        diagnostics['reason'] = str(error)
        return [], attempts, diagnostics
    names = requested_names(item['question'], spec)
    diagnostics['plan_status'] = 'scoped' if scopes else 'simple'
    diagnostics['scope_tags'] = sorted({g.kind for g in scopes}) if scopes else []
    total_exec = FAST.executions if matched else FAST.executions + RETRY.executions
    probe_left = int('entity_aware' in flags and bool(spec['entities']) and not scopes and not matched)
    reason = 'initial'
    for pass_number in (0, 1):
        budget = FAST
        if pass_number:
            if 'adaptive_retry' not in flags and any(c['status'] == 'nonempty' for c in pool):
                break
            if reason is None or perf_counter() >= deadline:
                break
            if 'adaptive_retry' in flags:
                budget = RETRY
                if reason == 'conflicting_answers':
                    budget = replace(FAST, executions=RETRY.executions, variants=RETRY.variants)
        per_pass = dict(reason=reason, limits=budget.__dict__, outcomes=[])
        diagnostics['passes'].append(per_pass)
        tick = perf_counter()
        if pass_number and 'adaptive_retry' not in flags:
            observed = ExpansionIndex(index).evidence(item['question'], spec, FAST.seeds, FAST.linked, True)
        else:
            complete = None
            if 'endpoint_route_completion' in flags:
                from endpoint_completion import complete_shortlist

                def complete(selected,scores,literals):
                    chosen, trace = complete_shortlist(
                        index,selected,scores,item['question'],spec,atoms,scopes,literals,budget,deadline)
                    per_pass['endpoint_completion'] = trace
                    return chosen

            observed = retrieve(index, item['question'], spec, budget, pass_number and reason == 'weak_anchor',
                                connected=bool(pass_number and 'adaptive_retry' in flags),
                                refine=bool(pass_number and 'v2_fit' in flags and reason != 'conflicting_answers'),
                                **({'complete':complete} if complete is not None else {}),
                                **({'selection_trace':per_pass} if measure_selector else {}))
        per_pass['retrieval_seconds'] = perf_counter() - tick
        per_pass['sources'] = [index.endpoints[ep][0] for ep in observed.endpoints]
        per_pass['name_hits'] = index.entity_hits.copy()
        H.evidence(observed)
        try:
            compiled = compile_pass(item, spec, atoms, scopes, observed, index, budget, flags,
                                    compiler, parents, seen, attempts, per_pass)
        except UnsupportedPlan as error:
            per_pass['failure'] = str(error)
            reason = 'no_grounded_candidate'
            continue
        per_pass['grounding_seconds'] = perf_counter() - tick - per_pass['retrieval_seconds']
        new_survivors = 0
        # Reserve budget for a possible targeted second pass in matched-budget mode.
        pass_limit = min(budget.executions, 5 if matched and not pass_number else budget.executions)
        for i, candidate in enumerate(execution_order(compiled)):
            if i >= pass_limit or len(details) >= total_exec or perf_counter() >= deadline:
                break
            query, endpoints = candidate['sparql'], candidate['endpoints']
            seen.add(query)
            candidate['witness'] = 'unknown'
            if probe_left and len(details) + 1 < total_exec and any(
                    group['anchors'] for group in candidate['provenance']):
                probe = witness_query(query)
                if probe:
                    probe_left -= 1
                    status, _, _ = watchdog_call(executor, probe, endpoints, deadline, cap=2)
                    details.append('probe')
                    per_pass['probe_status'] = status
                    candidate['witness'] = {'nonempty': 'witnessed', 'empty': 'impossible_on_selected_graphs'}.get(
                        status, 'unknown')
            tick = perf_counter()
            status, rows, signature = watchdog_call(executor, query, endpoints, deadline)
            details.append('query')
            H.attempt(query, endpoints, status)
            attempts[status] += 1
            candidate.update(status=status, rows=rows, answer_sha256=signature,
                             attempt_rank=len(details), execution_seconds=perf_counter() - tick)
            candidate.pop('placement')
            candidate_spec = candidate.pop('_spec', spec)
            candidate_atoms = candidate.pop('_atoms', atoms)
            if 'variant' in candidate:
                details_for_slots(candidate['provenance'], index.catalogs['predicate'], candidate_spec)
            per_pass['outcomes'].append(candidate)
            if status == 'empty':
                candidate['answer_sha256'] = answer_signature({})
                if require_nonempty:
                    continue
            elif not signature:
                continue
            features = candidate_features(item, candidate_spec, candidate_atoms, index, candidate, names)
            candidate['ranking_features'] = features
            candidate['ranking_score'] = (features['structural_fit'] + .20 * features['role_fit']
                                          + .45 * features['name_fit'] - .04 * (i + 1)
                                          + candidate['parent_hint'])
            if 'full_pool_rerank' in flags:
                candidate['ranking_score'] += (.12 * features['slot_fit_mean']
                                               + .035 * features['slot_fit_min']
                                               + .08 * candidate['quality']
                                               - .025 * min(4, features['extra_hops']))
            candidate['ranking_score'] += {'witnessed': .025,
                                           'impossible_on_selected_graphs': -.035}.get(candidate['witness'], 0.)
            if 'variant' in candidate:
                features.update(variant=candidate['variant'], schema_fit=candidate['schema_fit'],
                                variant_adjustment=candidate['variant_adjustment'])
                candidate['ranking_score'] += candidate['variant_adjustment']
            pool.append(candidate)
            new_survivors += 1
            if new_survivors == 5 and 'full_pool_rerank' not in flags:
                break
        ranked = rank_pool(pool)
        reason = confidence(ranked, challenge=bool(names or scopes))
    ranked = rank_pool(pool)
    # Keep detailed raw score channels for tried queries only, not every proposal.
    for record in diagnostics['passes']:
        for candidate in record['outcomes']:
            if 'variant' not in candidate:
                details_for_slots(candidate['provenance'], index.catalogs['predicate'], spec)
    diagnostics['pool'] = [{k: row[k] for k in ('sparql', 'endpoints', 'answer_sha256', 'ranking_score',
                                               'ranking_features', 'attempt_rank')} for row in ranked]
    diagnostics['query_executions'] = details.count('query')
    diagnostics['witness_probes'] = details.count('probe')
    diagnostics['outcomes'] = dict(attempts)
    diagnostics['failure'] = None if ranked else (
        'execution_timeout' if attempts['execution_timeout'] else
        'valid_empty' if attempts['empty'] else 'execution_error' if attempts['execution_error'] else
        'no_feasible_assignment_or_compile')
    diagnostics['seconds'] = perf_counter() - started
    return ranked[:3], attempts, diagnostics
