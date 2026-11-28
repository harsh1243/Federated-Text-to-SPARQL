"""Offline synthetic contract checks. No benchmark, credential or network is used."""
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from pyoxigraph import NamedNode, RdfFormat, Store
from release_io import BUNDLE, load, save
import s4_rule_grounder as D
from s4_assisted_evidence import lookup, reground, slot_hints
from s4_assisted_final import (DECIDE, Paused, cached_caller, choose, decide, process, report,
                               score_fixed)
from s4_assisted_plan import edit_plan, envelope, logical, triggers
from s4_endpoint_index import build_index
from s4_eval import rewrite
from hybrid_retrieval import HybridIndex, predict_hybrid, tokens
from s4_run_endpoint_grounded import answer_signature
from compiler import compile_template
from s4_answer_metrics import XSD, literal, metrics, row_key, term
from collections import Counter


class Encoder:
    def encode(self, texts):
        rows=np.zeros((len(texts),128))
        for i,text in enumerate(texts):
            for token in tokens(text):
                j=int.from_bytes(hashlib.sha256(token.encode()).digest()[:2],'big')%128
                rows[i,j]+=1
            rows[i]/=max(1,np.linalg.norm(rows[i]))
        return rows

    def query(self,text):
        return self.encode([text])[0]


class LocalExecutor:
    def __init__(self,store): self.store=store

    def rows(self,query,eps):
        actual=self.store.query(rewrite(query),named_graphs=[NamedNode(e) for e in eps])
        counts=Counter({row_key(term(v) for v in row):1 for row in actual})
        return ('nonempty' if counts else 'empty'),counts

    def evaluate(self,query,eps):
        status,counts=self.rows(query,eps)
        return status,counts.total(),answer_signature(counts) if counts else None


class AssistedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory()
        folder=Path(cls.tmp.name)
        sources=[]
        graph=Store()
        for name,triples in [('people','<urn:a> a <urn:Person>; <urn:name> "Ada"; <urn:member> <urn:g>.'),
                              ('groups','<urn:g> a <urn:Group>; <urn:title> "Green".')]:
            path=folder/(name+'.ttl')
            path.write_text(triples,encoding='utf8')
            url='https://example.invalid/'+name
            sources.append((url,path))
            graph.load(path=path,format=RdfFormat.TURTLE,to_graph=NamedNode(url))
        ip=folder/'index.sqlite'
        build_index(ip,sources)
        index=HybridIndex(ip,None,encoder=Encoder())
        compiler=compile_template
        cls.rt=SimpleNamespace(index=index,metadata={},compiler=compiler,executor=LocalExecutor(graph),
                               preview=lambda c:[])
        cls.item=envelope(dict(id='fixture',question='What is the name of the person?'),
            dict(sparql='SELECT ?name WHERE {\n?person a ?person_type .\n?person ?field ?name .\n}',
                 classes={'?person_type':'person'},properties={'?field':'name of person'},entities={}))

    @classmethod
    def tearDownClass(cls):
        cls.rt.index.close()
        cls.tmp.cleanup()

    def test_edits_and_binding_validation(self):
        plan=edit_plan(self.item,[dict(op='projection',value='(COUNT(?person) AS ?total)'),
                                  dict(op='filter',target='',value='FILTER(?name != "Bob")')])
        self.assertIn('COUNT',plan['sparql'])
        self.assertRaises(ValueError,edit_plan,self.item,[dict(op='projection',value='?ghost')])
        self.assertRaises(ValueError,edit_plan,self.item,[dict(op='triple',target='?absent a ?t .',value='')])
        self.assertRaises(ValueError,edit_plan,self.item,[dict(op='modifiers',value='SERVICE <urn:bad> {}')])
        hits=lookup(self.rt.index,dict(kind='predicate',text='name'))
        eid=next(iter(hits))
        self.assertRaises(ValueError,slot_hints,plan,[dict(slot='?person_type',evidence_id=eid)],hits)
        self.assertRaises(ValueError,slot_hints,plan,[dict(slot='?field',evidence_id='fake')],hits)

    def test_constraint_grounding_and_parity(self):
        base,_=predict_hybrid(self.item,self.rt.index,self.rt.compiler,self.rt.executor)
        plain,_=reground(self.item,self.rt.index,{},self.rt.compiler,self.rt.executor)
        self.assertTrue(base)
        self.assertEqual([c['sparql'] for c in base],[c['sparql'] for c in plain])
        for kind,text in [('class','person'),('predicate','name'),('entity','Ada')]:
            self.assertTrue(lookup(self.rt.index,dict(kind=kind,text=text)))
        paths=lookup(self.rt.index,dict(kind='path',text='member',source='person',target='group'))
        forward=next(v for v in paths.values() if v['steps'][0]['uri']=='urn:member'
                     and not v['steps'][0]['reverse'])
        revised=edit_plan(self.item,[dict(op='class',target='?group_type',value='group'),
            dict(op='predicate',target='?belongs',value='member of group'),
            dict(op='triple',value='?group a ?group_type .'),
            dict(op='triple',value='?person ?belongs ?group .')])
        repaired,_=reground(envelope(self.item,revised),self.rt.index,{'?belongs':[forward]},
                            self.rt.compiler,self.rt.executor)
        self.assertTrue(any('urn:member' in c['sparql'] for c in repaired))

    def test_review_with_lookup_and_empty_baseline(self):
        stages=[]
        def call(stage,prompt,ctx,tools):
            stages.append(stage)
            if stage=='review0':
                return 'lookup',dict(searches=[dict(kind='predicate',text='name')])
            if stage=='selection':
                return 'select_candidate',dict(candidate='C0',question_phrase='name',fact='projection',reason='name')
            key=next(k for k,v in ctx['lookup_history'][0]['hits'].items() if v['uri']=='urn:name')
            return 'review',dict(action='keep',edits=[],bindings=[dict(slot='?field',evidence_id=key)],reason='field')
        state={}
        fixed=process(self.item,[],self.rt,state,lambda:None,call)
        self.assertEqual(stages[:2],['review0','review1'])
        self.assertFalse(fixed['deterministic'])
        self.assertTrue(fixed['assisted'])
        self.assertTrue(state['review']['hints']['?field'])
        chosen=fixed['pool'][fixed['assisted'][0]]
        _,gold=self.rt.executor.rows(chosen['sparql'],chosen['endpoints'])
        scores=score_fixed(fixed,gold,{},self.rt.executor)
        row=dict(state,id='fixture',ranking=fixed,scores=scores)
        totals=report([row],1)
        self.assertEqual(totals['arms']['assisted']['ranks'][0]['correct'],1)
        self.assertEqual(totals['arms']['assisted']['new_top3_coverage'],1)

    def test_invalid_tool_and_gate_fall_back(self):
        pool,_=predict_hybrid(self.item,self.rt.index,self.rt.compiler,self.rt.executor)
        item=dict(self.item,question='How many people?')
        self.assertTrue(triggers(item,pool))
        def invalid(*args):return 'review',{'action':'revise','edits':[],'reason':'x','bindings':[]}
        state={}
        fixed=process(item,pool,self.rt,state,lambda:None,invalid)
        self.assertEqual(fixed['assisted'],fixed['deterministic'])
        self.assertIn('review',state['protocol_errors'])
        def forbidden(*args):self.fail('Ungated question reached the model')
        fixed=process(self.item,pool[:1],self.rt,{},lambda:None,forbidden)
        self.assertEqual(fixed['assisted'],[0])

    def test_credit_pause_and_cached_response(self):
        marker=Path(self.tmp.name)/'PAUSE'
        state={}
        sends=[]
        def send(*args,**kwargs):
            sends.append(1)
            if len(sends)==2:raise RuntimeError('Gateway HTTP 402: credit')
            return dict(content=[dict(type='tool_use',name='review',input={'action':'keep'})],usage={})
        call=cached_caller('fixture',state,lambda:None,marker,send)
        self.assertEqual(call('review0','p',{},[DECIDE]),call('review0','p',{},[DECIDE]))
        with self.assertRaises(Paused):call('review1','p',{},[DECIDE])
        self.assertTrue(marker.exists())
        marker.unlink()
        self.assertEqual(call('review1','p',{},[DECIDE])[0],'review')
        self.assertEqual(len(sends),3)

    def test_two_lookup_rounds(self):
        state={'lookup_history':[]}
        def lookup_twice(stage,prompt,ctx,tools):
            if stage=='review2':
                self.assertEqual([t['name'] for t in tools],['review'])
                self.assertEqual(len(ctx['lookup_history']),2)
                return 'review',dict(action='keep',reason='resolved',edits=[],bindings=[])
            return 'lookup',dict(searches=[dict(kind='class',text='person')])
        self.assertEqual(decide(self.item,state,self.rt.index,{},lookup_twice)['action'],'keep')
        def always_lookup(*args):
            return 'lookup',dict(searches=[dict(kind='class',text='person')])
        with self.assertRaisesRegex(ValueError,'budget'):
            decide(self.item,{'lookup_history':[]},self.rt.index,{},always_lookup)

    def test_selector_requires_distinguishing_evidence(self):
        base,_=predict_hybrid(self.item,self.rt.index,self.rt.compiler,self.rt.executor)
        first=base[0]
        query=re.sub(r'^SELECT.*?WHERE','SELECT (COUNT(?person) AS ?total) WHERE',
                     first['sparql'],count=1,flags=re.I|re.S)
        alt=dict(first,sparql=query,answer_sha256='alternative')
        item=dict(self.item,question='How many people are there?')
        def select(cid,fact):
            def answer(*args):
                return 'select_candidate',dict(candidate=cid,question_phrase='How many',reason='count',fact=fact)
            return choose(item,[first,alt],[first],[0,1],answer,lambda c:[])
        self.assertEqual(select('C1','projection'),[1,0])
        self.assertRaisesRegex(ValueError,'Unknown selection',select,'C9','projection')
        self.assertRaisesRegex(ValueError,'does not distinguish',select,'C1','triple0')

    def test_numeric_equivalence_and_paired_top_k(self):
        gold=Counter([row_key([literal('417',XSD+'integer')])])
        equivalent=Counter([row_key([literal('417.0000',XSD+'decimal')])])
        exact=metrics(equivalent,gold)
        self.assertTrue(exact['exact'])
        partial=metrics(equivalent+Counter(['other']),gold)
        record=dict(id='metric',triggers=[],protocol_errors={},
            ranking=dict(deterministic=[0],review_solver=[0,1],assisted=[1,0]),
            scores=dict(deterministic=[partial],review_solver=[partial,exact],assisted=[exact,partial],
                        candidate_pool=[partial,exact]))
        totals=report([record],1)
        self.assertEqual([r['correct'] for r in totals['arms']['review_solver']['ranks']],[0,1,1])
        self.assertAlmostEqual(totals['arms']['deterministic']['ranks'][0]['macro_f1'],2/3)
        self.assertEqual(totals['arms']['assisted']['top1_gains'],1)


if __name__=='__main__':unittest.main()
