"""Observed, slot-specific alternatives for the independent hybrid constraint solver."""
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from heapq import nlargest

import s4_rule_grounder as D
from s4_assisted_plan import digest, require, string
from s4_endpoint_grounder import EndpointEvidence
from s4_final_rank import repair_projection, rerank
from s4_final_retrieval import ExpansionIndex
from hybrid_retrieval import HybridEvidence, HybridGrounder
from s4_run_endpoint_grounded import candidate_queries, diverse_queries


def lookup(index, request):
    kind=request['kind']
    text=string(request['text'],200)
    class_score=lambda uri:index.catalogs['class'].score(text,uri)
    prop_score=lambda uri:index.catalogs['predicate'].score(text,uri)
    best={}
    def add(score, record):
        if score<=0 or (len(best)==5 and score<min(v[0] for v in best.values())):
            return
        key='E'+digest(record)[:20]
        if key not in best or best[key][0]<score:
            best[key]=(score,record)
        if len(best)>5:
            del best[max(best,key=lambda k:(-best[k][0],k))]
    if kind=='class':
        for ep,uri in index.nodes.values():
            add(class_score(uri),dict(kind=kind,uri=uri,endpoints=[ep],support='observed rdf:type'))
    elif kind=='predicate':
        for (node,p,ep),count in index.route_support.items():
            home,cls=index.nodes[node]
            add(prop_score(p),dict(kind=kind,uri=p,owner=cls,home=home,endpoint=ep,
                                   endpoints=sorted({home,ep}),support=count))
    elif kind=='entity':
        for rank,key in enumerate(index.name_keys(text)):
            for node,p,ep,value in index.db.execute(
                'SELECT node,predicate,endpoint,value FROM literal WHERE key=? ORDER BY node,predicate,endpoint,value',
                (key,)):
                home,cls=index.nodes[node]
                add(1/(rank+1),dict(kind=kind,value=value,uri=p,owner=cls,home=home,endpoint=ep,
                                    endpoints=sorted({home,ep}),support='observed value'))
    elif kind=='path':
        left=string(request['source'],200)
        right=string(request['target'],200)
        def clsfit(concept,node):
            return index.catalogs['class'].score(concept,index.nodes[node][1])
        graph=defaultdict(list)
        for (s,p,ep,t),support in index.edge_support.items():
            for a,b,reverse in ((s,t,False),(t,s,True)):
                graph[a].append((b,p,ep,reverse,support))
        def path_record(nodes,steps,score):
            physical=[]
            endpoints={index.nodes[n][0] for n in nodes}
            for i,(_,p,ep,reverse,support) in enumerate(steps):
                source,target=(nodes[i+1],nodes[i]) if reverse else (nodes[i],nodes[i+1])
                physical.append(dict(uri=p,endpoint=ep,reverse=reverse,source=index.nodes[source],
                                     target=index.nodes[target],support=support))
                endpoints.add(ep)
            add(score,dict(kind=kind,steps=physical,endpoints=sorted(endpoints),
                           join_variable='?bridge' if len(steps)==2 else None))
        starts=nlargest(16,(n for n in graph if clsfit(left,n)>0),key=lambda n:(clsfit(left,n),-n))
        for start in starts:
            edges=nlargest(24,graph[start],key=lambda e:(prop_score(e[1])+clsfit(right,e[0]),e[4],-e[0]))
            for edge in edges:
                middle=edge[0]
                if clsfit(right,middle)>0:
                    path_record([start,middle],[edge],clsfit(left,start)+clsfit(right,middle)+prop_score(edge[1]))
                for end in graph[middle]:
                    if end[0]==start or clsfit(right,end[0])<=0:
                        continue
                    path_record([start,middle,end[0]],[edge,end],clsfit(left,start)+clsfit(right,end[0])
                                +max(prop_score(edge[1]),prop_score(end[1]))-.15)
    else:
        raise ValueError('Unknown evidence kind')
    return {k:best[k][1] for k in sorted(best,key=lambda k:(-best[k][0],k))[:5]}


def slot_hints(plan, bindings, hits):
    require(isinstance(bindings,list) and len(bindings)<=12,'Invalid slot evidence list')
    out=defaultdict(list)
    rels={(m[2],m[3]) for m in D.triple_matches(plan['sparql']) if m[2]!='a'}
    subjects={m[1] for m in D.triple_matches(plan['sparql'])}
    for binding in bindings:
        slot=binding['slot']
        hit=hits.get(binding['evidence_id'])
        require(hit is not None,'Unknown evidence ID')
        group={'class':'classes','entity':'entities','predicate':'properties','path':'properties'}[hit['kind']]
        require(slot in plan[group],'Evidence does not match slot type')
        if hit['kind']=='path':
            require(any(p==slot and o in subjects for p,o in rels),'Path requires a relationship slot')
        out[slot].append(hit)
    return dict(out)


class ReviewedEvidence(HybridEvidence):
    def __init__(self, observed,index,spec,atoms,hints):
        super().__init__(observed,index,spec,atoms)
        self.hints=hints
        self.reviewed_routes={}

    def field_matches(self, attr, hit):
        entry=self.catalog[attr.table]
        uri,urls=entry['routes'][attr.term]
        return (uri==hit['uri'] and entry['class_uri']==hit['owner']
                and self.index.endpoints[hit['home']][0] in entry['class_urls']
                and self.index.endpoints[hit['endpoint']][0] in urls)

    def matches_step(self, start, edge, step):
        source,target=self.catalog[edge.source],self.catalog[edge.target]
        pred,urls=source['routes'][edge.term]
        home,cls=step['source']
        dest,other=step['target']
        return (pred==step['uri'] and self.index.endpoints[step['endpoint']][0] in urls
                and source['class_uri']==cls and self.index.endpoints[home][0] in source['class_urls']
                and target['class_uri']==other and self.index.endpoints[dest][0] in target['class_urls']
                and bool(edge.source!=start)==step['reverse'])

    def matches_predicate(self,edge,hit):
        entry=self.catalog[edge.source]
        uri,urls=entry['routes'][edge.term]
        return (uri==hit['uri'] and self.index.endpoints[hit['endpoint']][0] in urls
                and entry['class_uri']==hit['owner'] and self.index.endpoints[hit['home']][0] in entry['class_urls'])

    def relation_routes(self,start,end):
        if (start,end) in self.reviewed_routes:return self.reviewed_routes[start,end]
        paths=list(self.observed.relation_routes(start,end))
        for items in self.hints.values():
            for hit in items:
                if hit['kind']=='predicate':
                    for dest,edge in self.links[start]:
                        path=((start,dest,edge),)
                        if (dest==end and path not in paths and self.matches_predicate(edge,hit)
                                and (self.identity_requested or (edge.source,edge.term) not in self.identity_edges)):
                            paths.append(path)
                if hit['kind']!='path':continue
                frontier=[(start,())]
                for step in hit['steps']:
                    frontier=[(dst,(*path,(at,dst,edge))) for at,path in frontier
                              for dst,edge in self.links[at] if self.matches_step(at,edge,step)
                              and all(prior!=edge for _,_,prior in path)]
                for dest,path in frontier:
                    if dest!=end or path in paths:continue
                    if self.identity_requested or any((e.source,e.term) not in self.identity_edges for _,_,e in path):
                        paths.append(path)
        self.reviewed_routes[start,end]=paths
        return paths

    def reviewed_path_bonus(self,slot,path):
        for hit in self.hints.get(slot,[]):
            if hit['kind']=='predicate' and len(path)==1 and self.matches_predicate(path[0][2],hit):
                return .65
            if hit['kind']!='path' or len(path)!=len(hit['steps']):continue
            if all(self.matches_step(start,edge,step) for (start,_,edge),step in zip(path,hit['steps'])):
                return .65
        return 0.


class ReviewedGrounder(HybridGrounder):
    def table_score(self,var,table,fields,anchors):
        score=super().table_score(var,table,fields,anchors)
        entry=self.evidence.catalog[table]
        for s,p,o in self.triples:
            if s==var and p=='a' and any(h['kind']=='class' and entry['class_uri']==h['uri']
                and self.evidence.index.endpoints[h['endpoints'][0]][0] in entry['class_urls']
                for h in self.evidence.hints.get(o,())):
                return score+.65
        return score

    def hinted_options(self,var,table,hit,anchor=False):
        # Generate named alternatives through the frozen feasibility checks even
        # if they ranked below the ordinary three field options.
        branch=copy(self)
        ev=branch.evidence=object.__new__(type(self.evidence))
        vars(ev).update(vars(self.evidence))
        ev.attributes=[a for a in ev.attributes if ev.field_matches(a,hit)]
        branch.anchor_cache={}
        branch.field_cache={}
        if hit['kind']=='entity':
            key=D.normalized(hit['value'])
            ev.attributes=[a for a in ev.attributes if key in ev.literal_index[a.table,a.term]]
            ev.name_keys={**ev.name_keys}
            for slot,items in ev.hints.items():
                if hit in items and slot in self.spec['entities']:
                    ev.name_keys[D.normalized(self.spec['entities'][slot])]=[key]
        if anchor:return HybridGrounder.anchors_for(branch,var,table)
        return HybridGrounder.fields_for(branch,var,table)

    def fields_for(self,var,table):
        if (var,table) in self.field_cache:return self.field_cache[var,table]
        fields=super().fields_for(var,table)
        for i,slot,obj,_ in self.fields[var]:
            options=list(fields[i])
            for key in (slot,obj):
                for hit in self.evidence.hints.get(key,()):
                    if hit['kind'] not in ('entity','predicate'):continue
                    for opt in self.hinted_options(var,table,hit)[i]:
                        options.append(replace(opt,score=opt.score+.65))
            unique={}
            for opt in sorted(options,key=lambda o:-o.score):
                unique.setdefault((opt.attribute,opt.path,opt.literal),opt)
            fields[i]=list(unique.values())[:3]
        return fields

    def anchors_for(self,var,table):
        base=super().anchors_for(var,table)
        for hit in self.evidence.hints.get(var,()):
            if hit['kind']=='entity':
                opts=self.hinted_options(var,table,hit,True)
                if opts:return [replace(o,score=o.score+.65) for o in opts]
        return base


def reground(item,index,hints,compiler,executor):
    plan=repair_projection(item)
    spec,atoms=D.parse(plan['llm_a'])
    attempts=Counter()
    seeds=list(dict.fromkeys(ep for hits in hints.values() for h in hits for ep in h['endpoints']))
    for finder in (index,ExpansionIndex(index)):
        observed=finder.evidence(plan['question'],spec,24,24,True)
        if seeds:
            literals=index.answer_literals(plan['question'],spec)
            for slot,items in hints.items():
                for h in items:
                    if h['kind']=='entity':
                        node=index.node_ids[h['home'],h['owner']]
                        values=literals[node,h['uri'],h['endpoint']]
                        if h['value'] not in values:values.append(h['value'])
            _,scores=index.shortlist(plan['question'],spec,literals,24,24,True)
            eps=list(dict.fromkeys(seeds+list(observed.endpoints)))
            observed=EndpointEvidence(index,eps,literals,plan['question'],scores)
        ev=ReviewedEvidence(observed,index,spec,atoms,hints)
        variants=[(spec,atoms,False)]
        folded=D.collapse_literal_entities(spec,atoms,ev)
        if folded:variants.append((*folded,True))
        proposals=[]
        for revised,patterns,is_folded in variants:
            solver=ReviewedGrounder(revised,patterns,ev,plan['question'])
            proposals.extend((s/len(patterns)+.075*is_folded,t,is_folded) for s,t in solver.candidates())
        proposals.sort(key=lambda v:-v[0])
        queries=candidate_queries(proposals,compiler,ev.catalog,set(spec['classes'])|set(spec['props']),attempts)
        pool=[]
        for n,(_,rank,_,_,query,eps) in enumerate(diverse_queries(queries),1):
            status,rows,sig=executor.evaluate(query,eps)
            attempts[status]+=1
            if sig:pool.append(dict(sparql=query,endpoints=eps,selected_rank=rank,rows=rows,answer_sha256=sig))
            if len(pool)==5 or n==8:break
        if pool:return rerank(plan,pool,index)[:3],dict(attempts)
    return [],dict(attempts)
