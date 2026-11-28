import study_hooks as H
from collections import Counter
import hashlib,json,re,os,multiprocessing as mp
import s4_rule_grounder as D
from s4_endpoint_grounder import EndpointGrounder, FinalEndpointGrounder

def answer_signature(answer):
    """Fingerprint complete normalized rows, retaining bag multiplicities when present."""
    rows = sorted(answer.items()) if isinstance(answer, Counter) else sorted(answer)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def lower_cpu_priority():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.GetCurrentProcess.restype = wintypes.HANDLE
        api.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t))
        api.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
        api.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        process = api.GetCurrentProcess()
        allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not api.GetProcessAffinityMask(process, ctypes.byref(allowed), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        cpu = 1 << (allowed.value.bit_length() - 1)
        if not api.SetProcessAffinityMask(process, cpu) or not api.SetPriorityClass(process, 0x40):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.nice(15)
        if hasattr(os, 'sched_getaffinity'):
            os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})

class TimedExecutor:
    def __init__(self, endpoints, cache_size, dataset, timeout, low_cpu, numeric_equivalence=False):
        self.config = endpoints, cache_size, dataset, low_cpu, numeric_equivalence
        self.timeout = timeout
        self.connection = self.worker = None

    def evaluate(self, sparql, endpoints):
        if self.worker is None:
            ctx = mp.get_context('spawn')
            self.connection, remote = ctx.Pipe()
            self.worker = ctx.Process(target=execute_worker, args=(remote, *self.config), daemon=True)
            self.worker.start()
            remote.close()
            try:
                if not self.connection.poll(60) or self.connection.recv() is not True:
                    raise RuntimeError('Query worker did not start')
            except (EOFError, OSError) as error:
                raise RuntimeError('Query worker exited during startup') from error
        try:
            self.connection.send((sparql, endpoints))
            if self.connection.poll(self.timeout):
                return self.connection.recv()
        except (EOFError, OSError):
            self.close()
            return 'execution_error', 0, None
        self.close()
        return 'execution_timeout', 0, None

    def close(self):
        if self.worker is not None:
            self.connection.close()
            if self.worker.is_alive():
                self.worker.terminate()
            self.worker.join()
            self.worker.close()
            self.worker = self.connection = None

def candidate_queries(candidates, compiler, catalog, placeholders, attempted):
    seen = set()
    for rank, (quality, template, was_folded) in enumerate(candidates):
        if placeholders.intersection(re.findall(D.VAR, template)):
            attempted['unbound_slots'] += 1
            continue
        try:
            sparql, endpoints = compiler(template, catalog)
        except ValueError:
            attempted['compile_error'] += 1
            continue
        if sparql in seen:
            continue
        seen.add(sparql)
        yield quality, rank, template, was_folded, sparql, endpoints

def diverse_queries(candidates):
    remaining = [(candidate, set(candidate[-1]), set(re.findall(r'<[^<>]+>', candidate[-2])))
                 for candidate in candidates]
    selected = []
    while remaining:
        def quality(candidate):
            row, endpoints, terms = candidate
            overlap = max(((D.overlap(endpoints, e) + D.overlap(terms, t)) / 2
                           for e, t in selected), default=0)
            return row[0] - .14 * overlap

        i = max(range(len(remaining)), key=lambda k: quality(remaining[k]))
        row, endpoints, terms = remaining.pop(i)
        selected.append((endpoints, terms))
        yield row

def ground(item, index, compile_template, executor, normalize, seeds, expansion, max_plans,
           top_nonempty=1, improved=False, final_solver=False):
    record = {'id': item['id'], 'model': 'endpoint_deterministic', 'sparql': None,
              'sources': [], 'source_endpoints': []}
    if not item.get('llm_a'):
        return dict(record, status='no_skeleton')
    spec, matches = D.parse(item['llm_a'])
    if not matches:
        return dict(record, status='no_skeleton')
    question = item['question']
    improved = improved or final_solver
    evidence = index.evidence(question, spec, seeds, expansion, improved)
    record['source_endpoints'] = [index.endpoints[ep][0] for ep in evidence.endpoints]
    H.evidence(evidence)
    variants = [(spec, matches, False)]
    folded = D.collapse_literal_entities(spec, matches, evidence)
    if folded:
        variants.append((*folded, True))
    candidates = []
    planner_type = EndpointGrounder if improved else D.Grounder
    if final_solver:
        planner_type = FinalEndpointGrounder
    for variant, atoms, was_folded in variants:
        planner = planner_type(variant, atoms, evidence, question)
        candidates.extend((quality / len(atoms) + .075 * was_folded, template, was_folded)
                          for quality, template in planner.candidates())
    candidates.sort(key=lambda p: -p[0])
    record['candidate_count'] = len(candidates)
    placeholders = set(spec['classes']) | set(spec['props'])
    attempted = Counter()
    first = None
    selected = None
    shortlist = []
    compiled = candidate_queries(candidates, compile_template, evidence.catalog, placeholders, attempted)
    ordered = diverse_queries(compiled) if improved else compiled
    if H.active():
        ordered = list(ordered)
        H.count("rendered_templates",len(candidates))
        H.compiled(ordered)
    for number, (_, rank, template, was_folded, sparql, endpoints) in enumerate(ordered, 1):
        candidate = dict(record, template=template, sparql=sparql, endpoints=endpoints,
                         status='compiled', selected_rank=rank, literal_entity_folded=was_folded)
        if first is None:
            first = candidate
        if isinstance(executor, TimedExecutor):
            status, rows, signature = executor.evaluate(sparql, endpoints)
        else:
            outcome, answer = execute_candidate(candidate, executor, normalize)
            status, rows = outcome['status'], outcome.get('rows', 0)
            signature = answer_signature(answer) if answer else None
        attempted[status] += 1
        if status == 'empty' and H.enabled('no_reject'):
            signature = answer_signature({})
        H.attempt(sparql,endpoints,status)
        if signature:
            if selected is None:
                selected = candidate
            shortlist.append(dict(sparql=sparql, endpoints=endpoints, selected_rank=rank,
                                  rows=rows, answer_sha256=signature))
            if len(shortlist) == top_nonempty:
                break
        if number == max_plans:
            break
    return dict(selected or first or dict(record, status='no_plan'), attempts=dict(attempted),
                nonempty_candidates=shortlist)
