"""Independent endpoint retrieval with MiniLM, BM25 and observed RDF evidence."""
from collections import Counter, defaultdict
from functools import lru_cache
from dataclasses import replace
import re
import os
import sqlite3
from urllib.parse import unquote, urlsplit

import numpy as np
import study_hooks as H
from s4_run_endpoint_grounded import answer_signature
import s4_rule_grounder as D
from s4_endpoint_grounder import FinalEndpointGrounder, label
from s4_final_rank import FinalIndex, repair_projection, rerank
from s4_final_retrieval import ExpansionIndex
from s4_run_endpoint_grounded import candidate_queries, diverse_queries
from s4_rule_grounder import normalized


MODEL='sentence-transformers/all-MiniLM-L6-v2'
REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'


def local_encoder_path():
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL,revision=REVISION,local_files_only=True)


def tokens(text):
    text = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', text)
    return re.findall(r'[^\W_]+', text.casefold(), flags=re.UNICODE)


class Encoder:
    def __init__(self, path):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(1)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).eval()
        self.device = os.environ.get('STUDY_ENCODER_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def encode(self, texts):
        vectors = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 64):
                batch = self.tokenizer(texts[start:start+64], padding=True, truncation=True,
                                       max_length=256, return_tensors='pt').to(self.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch.attention_mask.unsqueeze(-1)
                mean = (hidden*mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors.append(self.torch.nn.functional.normalize(mean,dim=1).cpu().numpy())
        return np.concatenate(vectors)

    @lru_cache(maxsize=256)
    def query(self, text):
        return self.encode([text])[0]


class Catalog:
    """Independent lexical and cosine rankings fused over the same documents."""
    def __init__(self, documents, encoder):
        self.keys = sorted(documents)
        self.positions = {k:i for i,k in enumerate(self.keys)}
        texts = [documents[k] for k in self.keys]
        self.encoder = encoder
        self.vectors = encoder.encode(texts)
        corpus = [tokens(t) for t in texts]
        lengths = np.array(list(map(len,corpus)))
        norm = 1.2*(0.25+0.75*lengths/max(1,lengths.mean()))
        postings = defaultdict(list)
        for i,doc in enumerate(corpus):
            for token,frequency in Counter(doc).items():
                postings[token].append((i,2.2*frequency/(frequency+norm[i])))
        self.postings = {}
        for token,items in postings.items():
            indices, weights = zip(*items)
            idf = np.log1p((len(texts)-len(items)+0.5)/(len(items)+0.5))
            self.postings[token] = (np.array(indices), np.array(weights)*idf)

    @lru_cache(maxsize=256)
    def scores(self, text):
        lexical = np.zeros(len(self.keys))
        for token in sorted(set(tokens(text))):
            if token in self.postings:
                positions, weights = self.postings[token]
                lexical[positions] += weights
        dense = self.vectors @ self.encoder.query(text)
        combined = np.zeros(len(self.keys))
        for channel in (lexical,dense):
            order = np.argsort(-channel,kind='stable')[:32]
            order = order[channel[order]>0]
            # RRF with k=10; normalize the maximum two-channel score to one.
            combined[order] += 5.5/(11+np.arange(len(order)))
        return combined

    def score(self, text, key):
        pos = self.positions.get(key)
        return float(self.scores(text)[pos]) if pos is not None and text.strip() else 0.


class HybridIndex(FinalIndex):
    catalog_type = Catalog

    def __init__(self, path, model_path, encoder=None):
        super().__init__(path)
        encoder = encoder or Encoder(model_path)
        classes = {uri:' '.join(tokens(label(uri))) for _,uri in self.nodes.values()}
        owners = defaultdict(set)
        for node,uri,_ in self.route_support:
            owners[uri].add(classes[self.nodes[node][1]])
        predicates = {uri:' '.join([*tokens(label(uri)),*sorted(types)])
                      for uri,types in owners.items()}
        endpoints = {}
        for ep,(url,_) in self.endpoints.items():
            name = unquote(urlsplit(url).path)
            endpoints[ep] = ' '.join([*tokens(name),*sorted(self.classes[ep]),*sorted(self.terms[ep])])
        self.catalogs = {kind:self.catalog_type(docs,encoder) for kind,docs in
                        [('class',classes),('predicate',predicates),('endpoint',endpoints)]}
        # Corpus per benchmark. FTS5 ranks distinct observed lexical values.
        self.names = sqlite3.connect(':memory:')
        self.names.execute('CREATE VIRTUAL TABLE mentions USING fts5(value)')
        self.names.executemany('INSERT INTO mentions(value) VALUES (?)',
                               self.db.execute('SELECT DISTINCT key FROM literal ORDER BY key'))
        self.entity_hits = {}
        self.supports=defaultdict(set)
        for ep,uri in self.nodes.values():self.supports['class',uri].add(ep)
        for _,uri,ep in self.route_support:self.supports['predicate',uri].add(ep)

    def close(self):
        self.names.close()
        super().close()

    @lru_cache(maxsize=128)
    def name_keys(self, name):
        key = normalized(name)
        exact = [r[0] for r in self.db.execute('SELECT key FROM literal WHERE key=? LIMIT 1',(key,))]
        words = list(dict.fromkeys(tokens(name)))
        if not words or not any(any(c.isalpha() for c in w) for w in words):
            return exact
        expression = ' OR '.join('"'+w+'"' for w in words)
        results = self.names.execute(
            'SELECT value FROM mentions WHERE mentions MATCH ? AND value!=? ORDER BY rank,value LIMIT ?',
            (expression,key,8-len(exact)))
        return exact+[r[0] for r in results]

    def answer_literals(self, question, spec):
        found = super().answer_literals(question,spec)
        self.entity_hits = {}
        for mention in sorted(set(spec['entities'].values())):
            keys = self.name_keys(mention)
            self.entity_hits[normalized(mention)] = keys
            for key in keys:
                for node,p,ep,value in self.db.execute(
                        'SELECT node,predicate,endpoint,value FROM literal WHERE key=?',(key,)):
                    values=found[node,p,ep]
                    if value not in values:values.append(value)
        return found

    def endpoint_bonus(self, question, spec):
        ep_scores=self.catalogs['endpoint'].scores(question)
        bonus={ep:2*float(ep_scores[i]) for i,ep in enumerate(self.catalogs['endpoint'].keys)}
        # A rare role can nominate a source independently of endpoint name similarity.
        for kind,slots in [('class',spec['classes']),('predicate',spec['props'])]:
            catalog=self.catalogs[kind]
            for slot,desc in slots.items():
                scores=catalog.scores(slot+' '+desc)
                best=defaultdict(float)
                for i in np.flatnonzero(scores):
                    for ep in self.supports[kind,catalog.keys[i]]:
                        best[ep]=max(best[ep],float(scores[i]))
                for ep,s in best.items():bonus[ep]+=s/max(1,len(slots))
        return bonus

    def shortlist(self, question, spec, exact_literals, limit, expansion, improved=False):
        self.bonus = self.endpoint_bonus(question,spec)
        selected,scores=super().shortlist(question,spec,exact_literals,limit,expansion,improved)
        if not selected and not any(scores.values()):
            # A paraphrase may have no lexical seed at all.
            scores.update(self.bonus)
            selected=sorted(scores,key=lambda ep:(-scores[ep],ep))[:limit+expansion]
        return selected,scores

    def slot_seeds(self,spec,rank,scores,limit):
        for ep,bonus in self.bonus.items():scores[ep]+=bonus
        rank=sorted(scores,key=lambda ep:(-scores[ep],ep))
        return super().slot_seeds(spec,rank,scores,limit)


class HybridEvidence:
    def __init__(self, observed, index, spec, atoms):
        self.observed=observed
        self.index=index
        self.name_keys=index.entity_hits.copy()
        subjects={m[1] for m in atoms}
        self.relation_slots=sorted({m[2]+' '+spec['props'].get(m[2],'')
                                    for m in atoms if m[2]!='a' and m[3] in subjects})

    def __getattr__(self,name):
        return getattr(self.observed,name)

    def literal(self,attr,value):
        for key in self.name_keys.get(normalized(value),()):
            hit=self.literal_index[attr.table,attr.term].get(key)
            if hit is not None:return hit
        return self.observed.literal(attr,value)

    def mention_penalty(self,requested,bound):
        if not requested or bound is None:return 0.
        key=normalized(requested)
        actual=normalized(bound)
        candidates=self.name_keys.get(key,())
        if actual==key or actual not in candidates:return 0.
        return .20+.03*candidates.index(actual)

    def path_prior(self,path):
        prior=self.observed.path_prior(path)
        catalog=self.index.catalogs['predicate']
        return prior+.55*max((catalog.score(slot,self.catalog[e.source]['routes'][e.term][0])
                              for slot in self.relation_slots for _,_,e in path),default=0.)


class HybridGrounder(FinalEndpointGrounder):
    def table_score(self,var,table,fields,anchors):
        baseline=super().table_score(var,table,fields,anchors)
        uri=self.evidence.catalog[table]['class_uri']
        return baseline+.55*self.evidence.index.catalogs['class'].score(var+' '+self.types.get(var,''),uri)

    def anchors_for(self,var,table):
        return [replace(opt,score=opt.score-self.evidence.mention_penalty(self.anchors.get(var),opt.literal))
                for opt in super().anchors_for(var,table)]

    def fields_for(self,var,table):
        key=(var,table)
        if key in self.field_cache:return self.field_cache[key]
        ev=self.evidence
        fields={}
        for i,slot,obj,desc in self.fields[var]:
            requested=D.unquote(obj) if not obj.startswith('?') else self.spec['entities'].get(obj)
            conditions=sorted(self.conditions[obj])
            opts=[]
            for attr in ev.attributes:
                bound=ev.literal(attr,requested) if requested is not None else None
                if requested is not None and bound is None:
                    if not H.enabled("no_entity"):continue
                    bound = str(requested)
                paths=[()] if attr.table==table else ev.routes(table,attr.table)
                if not paths:continue
                path=min(paths,key=len)
                uri=ev.catalog[attr.table]['routes'][attr.term][0]
                score=D.attribute_score(slot,obj,desc,attr.term)-.30*len(path)
                score+=.55*ev.index.catalogs['predicate'].score(slot+' '+desc,uri)
                if conditions:
                    fit=sum(ev.literal(attr,value) is not None for value in conditions)
                    score+=.80*fit/len(conditions) if fit else -.35
                if obj in self.numeric:
                    sample=attr.values[:20]
                    numeric=sum(re.fullmatch(D.NUMBER,v.strip()) is not None for v in sample)
                    score+=.12 if numeric*2>=len(sample) else -.57
                if bound is not None:score+=.72-ev.mention_penalty(requested,bound)
                if score>-.12:opts.append(D.Option(score,attr,path,bound))
            fields[i]=sorted(opts,key=lambda v:(-v.score,v.attribute.term,v.attribute.table))[:3]
        self.field_cache[key]=fields
        return fields


def predict_modes(item,index,compilers,executor,finders=None):
    """Share retrieval and proposals; independently compile, execute, retry and rank each mode."""
    if index.groups:raise ValueError('Hybrid retrieval requires independent endpoints')
    plan=repair_projection(item)
    pools={mode:[] for mode in compilers}
    attempts={mode:Counter() for mode in compilers}
    if not plan.get('llm_a'):return pools,attempts
    spec,atoms=D.parse(plan['llm_a'])
    if not atoms:return pools,attempts
    for finder in (finders if finders is not None else (index,ExpansionIndex(index))):
        observed=finder.evidence(plan['question'],spec,24,24,True)
        H.evidence(observed)
        ev=HybridEvidence(observed,index,spec,atoms)
        variants=[(spec,atoms,False)]
        folded=D.collapse_literal_entities(spec,atoms,ev)
        if folded:variants.append((*folded,True))
        proposals=[]
        for variant,patterns,is_folded in variants:
            solver=HybridGrounder(variant,patterns,ev,plan['question'])
            proposals.extend((s/len(patterns)+.075*is_folded,t,is_folded) for s,t in solver.candidates())
        H.count('rendered_templates', len(proposals))
        proposals.sort(key=lambda v:-v[0])
        for mode,compiler in compilers.items():
            if pools[mode]:continue
            queries=candidate_queries(proposals,compiler,ev.catalog,set(spec['classes'])|set(spec['props']),attempts[mode])
            queries=list(queries)
            if H.active(): H.compiled(queries)
            pool=[]
            for n,(_,rank,_,_,query,eps) in enumerate(diverse_queries(queries),1):
                status,rows,signature=executor.evaluate(query,eps)
                H.attempt(query,eps,status)
                if status=='empty' and H.enabled('no_reject'):
                    signature=answer_signature({})
                attempts[mode][status]+=1
                if signature:pool.append(dict(sparql=query,endpoints=eps,selected_rank=rank,rows=rows,answer_sha256=signature))
                if len(pool)==5 or n==8:break
            pools[mode]=rerank(plan,pool,index)[:3]
        if all(pools.values()):break
    return pools,attempts


def predict_hybrid(item,index,compiler,executor):
    pools,attempts=predict_modes(item,index,{'independent':compiler},executor)
    return pools['independent'],dict(attempts['independent'])
