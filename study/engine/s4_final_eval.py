from collections import Counter
import os
import hashlib,json,re,zlib,multiprocessing as mp
from pyoxigraph import NamedNode,Store
from s4_answer_metrics import row_key,term
from s4_eval import rewrite
from s4_run_endpoint_grounded import TimedExecutor,ground,answer_signature,lower_cpu_priority
from s4_final_rank import repair_projection,rerank
import s4_rule_grounder as D

def query_worker(pipe, path, bag):
    if os.environ.get('STUDY_QUERY_PRIORITY') != 'normal':
        lower_cpu_priority()
    store = Store.read_only(str(path))
    with pipe:
        pipe.send(True)
        while True:
            try:
                query, endpoints = pipe.recv()
            except EOFError:
                return
            try:
                local = rewrite(query)
                if re.search(r'\bSERVICE\s+(?:SILENT\s+)?[<?]', local, re.I):
                    raise ValueError('Unresolved SERVICE')
                counts = Counter()
                for row in store.query(local, named_graphs=[NamedNode(e) for e in endpoints]):
                    key = row_key(term(value) for value in row)
                    if bag:
                        counts[key] += 1
                    else:
                        counts[key] = 1
                pipe.send(('nonempty' if counts else 'empty', counts))
            except (SyntaxError, ValueError, OSError, MemoryError) as error:
                pipe.send(('execution_error', type(error).__name__))

class CachedExecutor(TimedExecutor):
    def __init__(self, directory, dataset, db):
        self.path = directory / 'graphs'
        self.dataset, self.db = dataset, db
        self.worker = self.connection = None
        self.timeout = 15
        self.startup_timeout = 30

    def open(self):
        if self.worker:
            return
        ctx = mp.get_context('spawn')
        self.connection, child = ctx.Pipe()
        self.worker = ctx.Process(target=query_worker, args=(child, self.path, self.dataset == 'fkgqa'),
                                  daemon=True)
        self.worker.start()
        child.close()
        try:
            if self.connection.poll(self.startup_timeout) and self.connection.recv() is True:
                return
        except (EOFError, OSError):
            pass
        self.close()
        raise RuntimeError('Query worker failed to open the snapshot store.')

    def rows(self, query, endpoints):
        key = hashlib.sha256(json.dumps([query, sorted(set(endpoints))],
                                        ensure_ascii=False).encode()).hexdigest()
        cached = self.db.execute('SELECT status, answer FROM answers WHERE key=?', (key,)).fetchone()
        if cached:
            return cached[0], Counter(json.loads(zlib.decompress(cached[1])))
        self.open()
        try:
            self.connection.send((query, sorted(set(endpoints))))
            if self.connection.poll(self.timeout):
                status, data = self.connection.recv()
            else:
                self.close()
                status, data = 'execution_timeout', None
        except (OSError, EOFError):
            self.close()
            status, data = 'worker_exit', None
        if status == 'worker_exit' or data == 'MemoryError':
            raise RuntimeError('The query worker reached a resource limit. Resume from the checkpoint.')
        counts = data if isinstance(data, Counter) else Counter()
        # A timeout is operational, and is deliberately eligible for retry on resume.
        if status != 'execution_timeout':
            self.db.execute('INSERT OR REPLACE INTO answers VALUES (?,?,?)',
                            (key, status, zlib.compress(json.dumps(counts).encode())))
        return status, counts

    def evaluate(self, query, endpoints):
        status, counts = self.rows(query, endpoints)
        return status, counts.total(), answer_signature(counts) if counts else None

def infer(item, index, compiler, executor, previous=None):
    repaired = repair_projection(item)
    # The cached solver output is reusable when inputs and shortlist match, every
    # executed query terminated, and its nonempty candidates replay successfully.
    reuse = False
    if previous is not None and repaired is item and item.get('llm_a') and not previous.get('attempts', {}).get('execution_timeout'):
        spec, atoms = D.parse(item['llm_a'])
        if atoms:
            literals = index.answer_literals(item['question'], spec)
            initial, scores = index.shortlist(item['question'], spec, literals, 24, 24, True)
            selected = index.cover_joined_roles(initial, spec, scores, index.endpoints)
            reuse = [index.endpoints[ep][0] for ep in selected] == previous['source_endpoints']
    if reuse:
        pool = []
        for c in previous.get('nonempty_candidates', []):
            status, n, signature = executor.evaluate(c['sparql'], c['endpoints'])
            if status != 'nonempty':
                break
            pool.append(dict(c, rows=n, answer_sha256=signature))
        else:
            return rerank(repaired, pool, index), False, previous.get('attempts', {})
    proposal = ground(repaired, index, compiler, executor, None, 24, 24, 8, 5, True, True)
    return (rerank(repaired, proposal.get('nonempty_candidates', []), index),
            repaired is not item, proposal.get('attempts', {}))
