"""Prepare named graphs and run reproducible deterministic ablations on Kaggle."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'engine'))
from pyoxigraph import NamedNode, RdfFormat, Store
from compiler import compile_template
import s4_rule_grounder as D
import study_hooks as hooks
from worker_budget import budget
from s4_answer_metrics import metrics
from s4_endpoint_grounder import EndpointEvidence
from s4_endpoint_index import SAME_AS
from s4_final_eval import CachedExecutor
from s4_final_rank import FinalIndex, repair_projection
from s4_final_retrieval import predict
from s4_same_parent import SameParentConstraint
from improvement_config import CONFIGS as IMPROVED_CONFIGS


CONFIGS = {
    'complete': (), 'hybrid_original_ranking': (), 'hybrid_same_parent': (),
    'hybrid_same_parent_original_ranking': (),
    'lexical': (), 'without_class_applicability': ('no_class',),
    'without_instance_link_support': ('no_live',),
    'without_class_and_instance_support': ('no_class','no_live'),
    'without_entity_verification': ('no_entity',),
    'without_arc_consistency': ('no_arc',), 'without_final_rejection': ('no_reject',),
    'without_sameas': ('no_sameas',), 'without_cross_endpoint_ref': ('no_cross_ref',),
    'oracle': (),
    **{name: () for name in IMPROVED_CONFIGS},
}


def read(path):
    return json.loads(path.read_bytes())


def prepare(data, work, *, existing_only=False):
    work.mkdir(parents=True, exist_ok=True)
    marker = work / 'loaded.json'
    with sqlite3.connect((data/'index.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        registry = list(db.execute('SELECT id,url FROM endpoint ORDER BY id'))
    with ZipFile(data / 'graphs.zip') as archive:
        identities = {url:str(archive.getinfo(f'{i}.ttl').CRC) for i,url in registry}
        loaded = read(marker) if marker.exists() else {}
        if loaded == identities and (work/'graphs'/'CURRENT').exists():
            return
        if existing_only:
            raise ValueError(f'Incomplete frozen graph store: {work / "graphs"}')
        if not (work/'graphs'/'CURRENT').exists():
            loaded = {}
        store = Store(str(work/'graphs'))
        for i,url in registry:
            if loaded.get(url) == identities[url]:
                continue
            graph = NamedNode(url)
            store.clear_graph(graph)
            with archive.open(f'{i}.ttl') as stream:
                store.bulk_load(stream, format=RdfFormat.TURTLE, to_graph=graph, lenient=True)
            store.flush()
            loaded[url] = identities[url]
            tmp = marker.with_suffix('.tmp')
            tmp.write_text(json.dumps(loaded), encoding='utf8')
            tmp.replace(marker)
        del store


class OracleIndex:
    """Supply annotated sources, class/property IRIs and named values before solving."""
    def __init__(self, index, gold, urls):
        self.index, self.gold = index, gold
        self.eps = [index.ids_by_url[u] for u in sorted(set(urls))]

    def evidence(self, question, spec, *args):
        index, gold = self.index, self.gold
        lookup = dict(spec, entities={**spec['entities'],
                      **{f'__oracle{i}':v for i,v in enumerate(gold['entities'])}})
        literals = index.answer_literals(question,lookup)
        _, scores = index.shortlist(question,spec,literals,24,0,True)
        eps = sorted(self.eps,key=lambda ep:(-scores.get(ep,0),ep))
        ev = EndpointEvidence(index,eps,literals,question,scores)
        classes, props = set(gold['classes']), set(gold['properties'])
        allowed = {a for a,t in ev.catalog.items() if not classes or t['class_uri'] in classes}
        ev.names = {a:n for a,n in ev.names.items() if a in allowed}
        def valid(a,t):
            return a in allowed and ev.catalog[a]['routes'][t][0] in props
        ev.attributes = [a for a in ev.attributes if valid(a.table,a.term)]
        for src,edges in ev.links.items():
            ev.links[src] = [(dst,e) for dst,e in edges if src in allowed and dst in allowed and valid(e.source,e.term)]
        return ev

    def __getattr__(self, name):
        return getattr(self.index,name)


def retrieval(index, ev, item, gold, urls):
    """Probe the first-pass catalog before any retry. Component rankings are diagnostic."""
    spec,_ = D.parse(repair_projection(item)['llm_a'])
    pool = {'classes':set(), 'properties':set(), 'entities':set()}
    if ev:
        for entry in ev.catalog.values():
            pool['classes'].add(entry['class_uri'])
            pool['properties'].update(uri for uri,_ in entry['routes'].values())
        for attr in ev.attributes:
            pool['entities'].update(attr.values)
    hints = {'classes':[v+' '+d for v,d in spec['classes'].items()],
             'properties':[v+' '+d for v,d in spec['props'].items()],
             'entities':[*spec['entities'].values(),
                         *(D.unquote(v) for v in re.findall(D.QUOTED,spec['skeleton']))]}
    result, full = {}, []
    for kind,k in [('properties',10),('classes',10),('entities',8)]:
        if kind not in gold:
            continue
        required=set(gold[kind])
        if kind=='entities':
            required={D.normalized(v) for v in required}
            observed={D.normalized(v) for v in pool[kind]}
            lists=[index.name_keys(h) for h in dict.fromkeys(hints[kind]) if h]
            top=[]
            for pos in range(k):
                for candidates in lists:
                    if pos<len(candidates) and candidates[pos] in observed and candidates[pos] not in top:
                        top.append(candidates[pos])
            top=top[:k]
            pool[kind]=observed
        else:
            catalog=index.catalogs['class' if kind=='classes' else 'predicate']
            ranked=sorted(((max((catalog.score(h,v) for h in hints[kind]),default=0.),v)
                           for v in pool[kind]),key=lambda pair:(-pair[0],pair[1]))
            top=[v for score,v in ranked if score>0][:k]
        if required:
            result[kind+'_recall_at_'+str(k)]=len(required.intersection(top))/len(required)
            result['all_'+kind+'_at_'+str(k)]=int(required.issubset(top))
            result['all_'+kind+'_in_catalog']=int(required<=pool[kind])
            full.append(required.issubset(top))
    if urls:
        selected=[index.endpoints[ep][0] for ep in ev.endpoints] if ev else []
        top=set(selected[:20]);required=set(urls)
        result.update(endpoint_recall_at_20=len(top&required)/len(required),
                      endpoint_precision_at_20=len(top&required)/max(1,len(top)),
                      all_endpoints_at_20=int(required<=top),
                      all_endpoints_in_shortlist=int(required<=set(selected)))
        full.append(required<=top)
        if 'unavailable' not in gold:
            result['complete_component_coverage_at_k']=int(all(full))
    return result


def score_pool(pool, executor, gold):
    scores = []
    for c in pool:
        status, answer = executor.rows(c['sparql'],c['endpoints'])
        if status not in ('empty','nonempty'):
            raise RuntimeError(f'Cannot verify selected query: {status}')
        scores.append(metrics(answer,gold))
    return scores


def audit_compiled(trace, executor, gold, limit):
    # This runs only after selection. A timeout or a diagnostic limit leaves an unknown.
    attempted = {q for q,_,_ in trace['attempted']}
    queries = dict(trace['compiled'])
    flags, audited, failed = {}, 0, 0
    for q,eps in sorted(queries.items(), key=lambda pair:pair[0] not in attempted):
        if q not in attempted and limit>=0 and audited>=limit:
            continue
        if q not in attempted:
            audited+=1
        state,answer=executor.rows(q,eps)
        if state in ('empty','nonempty'):
            flags[q]=answer==gold
        else:
            failed+=1
    def present(group):
        if any(flags.get(q) for q in group):return True
        if all(q in flags for q in group):return False
        return None
    retained={q for q,_,s in trace['attempted'] if s=='nonempty' or (s=='empty' and hooks.enabled('no_reject'))}
    compiled_ok=present(queries)
    # A successful descendant witnesses an ancestor assignment. Unmaterialized
    # role domains have no executable answer and cannot certify a failed match.
    early={s:(False if not trace['counts'][s] else True if compiled_ok else None)
           for s in ('raw_role_product','field_domain_product','anchored_domain_product',
                     'arc_domain_product','complete_beam_assignments','rendered_templates')}
    return dict(**early,compiled=compiled_ok, attempted=present(attempted), retained=present(retained),
                unique_compiled=len(queries), scored_for_survival=len(flags), unresolved_execution=failed)


def class_placement_diagnostic(trace, required_classes):
    """Can distinct role placements cover the reference class set at this stage?"""
    def feasible(roles):
        if any(not choices for choices in roles) or len(required_classes)>len(roles):return False
        # Bipartite matching lets equivalent variables compete for the same class.
        owner={}
        def assign(cls,seen):
            for i,choices in enumerate(roles):
                if i in seen or cls not in choices:continue
                seen.add(i)
                if i not in owner or assign(owner[i],seen):
                    owner[i]=cls
                    return True
            return False
        return all(assign(cls,set()) for cls in required_classes)
    stages=('raw_role_product','field_domain_product','anchored_domain_product',
            'arc_domain_product','complete_beam_assignments')
    return {s:any(feasible(v) for v in trace['domains'].get(s,[])) for s in stages} if required_classes else {}


def run(dataset, config, data, work, limit, seed, audit, workers, matched=False, *,
        plans_path=None, snapshot_work=None, measure_selector=False):
    prepare(data, snapshot_work or work, existing_only=snapshot_work is not None)
    input_path = plans_path or ROOT.parent/'plans'/f'{dataset}_LLMA.json.gz'
    rows = json.loads(gzip.decompress(input_path.read_bytes())) if input_path.suffix == '.gz' else read(input_path)
    plans=sorted(rows,key=lambda x:x['id'])
    random.Random(seed).shuffle(plans)
    if limit:plans=plans[:limit]
    out=work/'results'/f'{config}{"_matched" if matched else ""}_audit{audit}'
    out.mkdir(parents=True,exist_ok=True)
    sources=[Path(__file__),ROOT/'worker_budget.py',*sorted((ROOT/'engine').glob('*.py')),data/'provenance.json',
             input_path,data/'components.json',data/'references.jsonl.gz',data/'index.sqlite']
    if config!='lexical':
        sources.extend(sorted(p for p in (ROOT/'encoder').rglob('*') if p.is_file()))
    if config.startswith('hybrid_same_parent'):sources.append(data/'parents.json')
    if config in IMPROVED_CONFIGS:
        sources.extend([data/'graphs.zip',data/'cohort.json'])
        if (data/'parents.json').exists() and 'soft_parent' in IMPROVED_CONFIGS[config]:
            sources.append(data/'parents.json')
    digest=hashlib.sha256()
    for path in sources:
        with path.open('rb') as source:
            for chunk in iter(lambda:source.read(1024*1024),b''):
                digest.update(chunk)
    if measure_selector:
        digest.update(b'shortlist-timing')
    revision=out/'VERSION'
    if revision.exists() and revision.read_text()!=digest.hexdigest():
        raise ValueError('Study code or inputs changed. Select a new working directory.')
    revision.write_text(digest.hexdigest())
    pending=[plan for plan in plans if not (out/(plan['id']+'.json')).exists()]
    if not pending:
        print(dataset,config,'already complete',len(plans),flush=True)
        return
    devices, settings = budget(dataset, config!='lexical', workers, len(pending))
    print(dataset,config,'pending',len(pending),'worker budget',settings,'devices',devices,flush=True)
    args=(dataset,config,data,snapshot_work or work,out,pending,audit,len(devices))
    started=time.perf_counter()
    if len(devices)==1:
        run_worker(*args, devices[0], matched, plans_path is not None, measure_selector)
    else:
        context=mp.get_context('spawn')
        cursor=context.Value('i',0)
        with ProcessPoolExecutor(len(devices),mp_context=context,initializer=set_cursor,
                                 initargs=(cursor,)) as pool:
            jobs=[pool.submit(run_worker,*args,device,matched,plans_path is not None,measure_selector)
                  for device in devices]
            for job in jobs:
                job.result()
    unfinished=[p['id'] for p in pending if not (out/(p['id']+'.json')).is_file()]
    if unfinished:raise RuntimeError(f'{len(unfinished)} questions still pending')
    print(dataset,config,'finished cohort',len(plans),'wall seconds',round(time.perf_counter()-started,1),flush=True)


_cursor=None


def set_cursor(cursor):
    global _cursor
    _cursor=cursor


def next_plans(plans):
    if _cursor is None:
        yield from plans
        return
    while True:
        with _cursor.get_lock():
            i=_cursor.value
            if i>=len(plans):return
            _cursor.value+=1
        yield plans[i]


class SavedPlanAudit:
    """Keep inference-time execution failures fixed in the offline diagnostic."""

    def __init__(self, executor, attempted):
        self.executor = executor
        self.failed = {query: status for query, _, status in attempted if status not in ('empty', 'nonempty')}

    def rows(self, query, endpoints):
        if query in self.failed:
            return self.failed[query], {}
        return self.executor.rows(query, endpoints)


def run_worker(dataset,config,data,work,out,plans,audit,worker_count,device,matched=False,
               saved_plan_replay=False,measure_selector=False):
    os.environ['STUDY_ENCODER_DEVICE']='cpu' if device is None else f'cuda:{device}'
    if device is not None:
        import torch
        torch.cuda.set_device(device)
    improved = IMPROVED_CONFIGS.get(config)
    use_parents = config.startswith('hybrid_same_parent') or (improved and 'soft_parent' in improved)
    parents=read(data/'parents.json') if use_parents and (data/'parents.json').exists() else None
    with gzip.open(data/'references.jsonl.gz','rt',encoding='utf8') as stream:
        refs={r['id']:r for r in map(json.loads,stream)}
    components=read(data/'components.json')
    if config!='lexical':
        from hybrid_retrieval import HybridIndex, predict_modes
        from hybrid_rerank import rerank_order
        from improved_grounding import ImprovedIndex
        make_index = ImprovedIndex if improved and 'adaptive_retrieval' in improved else HybridIndex
        index=make_index(data/'index.sqlite',ROOT/'encoder')
        if improved and 'endpoint_route_completion' in improved:
            from endpoint_completion import IndexedRoutes
            index.endpoint_completion_routes=IndexedRoutes(index)
    else:
        index=FinalIndex(data/'index.sqlite')
    db=sqlite3.connect(':memory:')
    db.execute('CREATE TABLE answers(key TEXT PRIMARY KEY,status TEXT,answer BLOB)')
    executor=CachedExecutor(work,dataset,db)
    if improved:
        executor.startup_timeout = 90
    skip_identity = config=='without_sameas' and not any(
        p==SAME_AS for _,p,_,_ in index.edge_support)
    try:
        if improved:
            executor.open()
        for item in next_plans(plans):
            key=item['id']; target=out/(key+'.json')
            if target.exists():continue
            reference=refs[key]; comp=components[key]
            skipped=None
            if skip_identity:
                skipped='No indexed owl:sameAs edges'
            if config=='oracle' and (not reference['endpoints'] or 'unavailable' in comp):
                skipped='Missing component or endpoint annotations'
            rec=dict(id=key,dataset=dataset,configuration=config,question_workers=worker_count,
                     encoder_device=os.environ['STUDY_ENCODER_DEVICE'] if config!='lexical' else None)
            if skipped:
                rec['skipped']=skipped
            else:
                if not improved:
                    executor.close()
                db.execute('DELETE FROM answers')
                trace=hooks.start(CONFIGS[config])
                if not improved:
                    hooks.flags.add('record_domains')
                t=time.perf_counter()
                if improved:
                    from improved_pipeline import predict_improved
                    pool, attempts, diagnostics = predict_improved(
                        item, index, compile_template, executor, improved, parents,
                        matched=matched, require_nonempty=True, measure_selector=measure_selector)
                elif config=='lexical':
                    pool,_=predict(item,index,compile_template,executor)
                else:
                    compiler=SameParentConstraint(compile_template,parents) if parents is not None else compile_template
                    finders=[OracleIndex(index,comp,reference['endpoints'])] if config=='oracle' else None
                    pools,_=predict_modes(item,index,{'study':compiler},executor,finders)
                    pool=pools['study']
                    if not config.endswith('original_ranking'):
                        pool=[pool[i] for i in rerank_order(item,pool,index.catalogs)]
                seconds=time.perf_counter()-t
                gold=Counter(reference['answers'])
                scores=score_pool(pool,executor,gold)
                top=scores[0] if scores else {'exact':False,'f1':0.}
                rec.update(answer_em=top['exact'],f1=top['f1'],seconds=seconds,
                           returned=len(pool),counts=dict(trace['counts']),
                           ranked_answer_signatures=[c['answer_sha256'] for c in pool],
                           top2_answer_em=any(s['exact'] for s in scores[:2]),
                           top2_f1=max((s['f1'] for s in scores[:2]),default=0.),
                           top3_f1=max((s['f1'] for s in scores),default=0.),
                           top3_answer_em=any(s['exact'] for s in scores),
                           strict_query_em=(bool(pool) and pool[0]['sparql'].strip()==reference['query'].strip()
                                            if dataset=='spider' else None),
                           cached_baseline_exact=reference['previous_exact'],
                           attempts=dict(Counter(s for _,_,s in trace['attempted'])))
                if config=='complete':
                    first=next(iter(trace['evidence']),None)
                    rec['retrieval']=retrieval(index,first,item,comp,reference['endpoints'])
                    rec['survival']=audit_compiled(trace,executor,gold,audit)
                    rec['survival']['returned_top3']=rec['top3_answer_em']
                    rec['gold_class_feasibility']=class_placement_diagnostic(trace,comp.get('classes',[]))
                if improved:
                    rec['predictions'] = [{'sparql':c['sparql'],'endpoints':c['endpoints'],
                                           'answer_sha256':c['answer_sha256'],'metrics':score}
                                          for c,score in zip(pool,scores)]
                    rec['diagnostics'] = diagnostics
                    rec['attempts'] = dict(attempts)
                    first_evidence = next(iter(trace['evidence']), None)
                    rec['retrieval'] = (retrieval(index, first_evidence, item, comp, reference['endpoints'])
                                        if first_evidence is not None or not saved_plan_replay else {})
                    diagnostic_executor = (SavedPlanAudit(executor, trace['attempted'])
                                           if saved_plan_replay else executor)
                    rec['survival'] = audit_compiled(trace,diagnostic_executor,gold,audit)
                    rec['reference_sources'] = reference['endpoints']
                    rec['reference_parent_count'] = len({parents.get(u) or u for u in reference['endpoints']}) if parents else None
                    rec['matched_budget'] = matched
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec),encoding='utf8')
            tmp.replace(target)
    finally:
        hooks.trace=None
        executor.close();index.close();db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['fkgqa','spider'],required=True)
    p.add_argument('--config',choices=CONFIGS,default='complete')
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--seed',type=int,default=20261127)
    p.add_argument('--audit-extra',type=int,default=0,help='Untried compiled queries per question; -1 audits all')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--workers',default='1',help='auto or a positive maximum for concurrent questions')
    p.add_argument('--matched-budget',action='store_true',help='Cap improved configurations at eight total evaluations')
    a=p.parse_args()
    if a.workers!='auto' and (not a.workers.isdecimal() or int(a.workers)<1):
        p.error('--workers must be auto or a positive integer')
    data=ROOT/'data'/a.dataset
    work=a.work/a.dataset
    if a.prepare_only:prepare(data,work)
    elif a.matched_budget and a.config not in IMPROVED_CONFIGS:
        p.error('--matched-budget applies to improved configurations')
    else:run(a.dataset,a.config,data,work,a.limit,a.seed,a.audit_extra,a.workers,a.matched_budget)
