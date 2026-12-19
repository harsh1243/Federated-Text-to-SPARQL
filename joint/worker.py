"""Each process owns the encoder, indices and supervised query subprocesses."""

from policy import *
import zlib, atexit
from multiprocessing.util import Finalize

resources = {}
encoder = None


def close():
    for ix, ex, db in resources.values():
        ex.close()
        ix.close()
        db.close()
    resources.clear()


def get(d, base):
    global encoder
    if encoder is None:
        encoder = SharedEncoder(S / "encoder")
        Finalize(None, close, exitpriority=20)
    if (d, base) not in resources:
        ix = build(d, encoder)
        ix.ab_identity = sum(1 for _, pred, _, _ in ix.edge_support if pred == study.SAME_AS)
        db = sqlite3.connect(":memory:")
        db.execute("CREATE TABLE answers(key TEXT PRIMARY KEY,status TEXT,answer BLOB)")
        ex = study.CachedExecutor(ROOT / "snap" / d, d, db)
        ex.startup_timeout = 120
        ex.open()
        resources[d, base] = (ix, ex, db)
    return resources[d, base]


def one(job):
    d, p, key, arm = job
    ix, ex, db = get(d, False)
    item = plans(d, p)[key]
    db.execute("DELETE FROM answers")
    import os

    pre = time.time()
    if not hasattr(ix, "ab_seen"):
        ix.ab_seen = 0
    ix.ab_seen += 1
    trace = study.hooks.start([HOOK[arm]] if arm in HOOK else [])
    start = time.perf_counter()
    try:
        returned, attempts, diag, info = predict(item, ix, ex, arm, d, key)
        elapsed = info["seconds"]
        info.update(pid=os.getpid(), start=pre, number=ix.ab_seen)
        pool = diag.get("pool", [])
        assert [x["sparql"] for x in pool[:3]] == [x["sparql"] for x in returned]
        orders = rank_variants(pool, ix, item)
        # Only now load labels. Scoring cannot issue new queries.
        ref = refs(d)[key]
        gold = Counter(ref["answers"])
        passes = diag["passes"]
        query = diag.get("query_executions", 0)
        probe = diag.get("witness_probes", 0)
        assert query + probe <= info["cap"] and query == len(trace["attempted"])
        for i, b in enumerate(passes):
            cap = 48 if i == 0 or b["reason"] == "conflicting_answers" else 64
            assert len(b["sources"]) <= cap and len(b["outcomes"]) <= (8 if i == 0 else 6)

        def cached(q, e):
            h = hashlib.sha256(
                json.dumps([q, sorted(set(e))], ensure_ascii=False).encode()
            ).hexdigest()
            pair = db.execute("SELECT status,answer FROM answers WHERE key=?", (h,)).fetchone()
            assert pair and pair[0] == "nonempty"
            return study.metrics(Counter(json.loads(zlib.decompress(pair[1]))), gold)

        metrics = [cached(x["sparql"], x["endpoints"]) for x in pool]
        for x, y in zip(pool, metrics):
            x["metrics"] = y
        first = None  # Skip post-hoc retrieval diagnostics outside the timed prediction.
        retrieval = (
            study.retrieval(ix, first, item, components(d)[key], ref["endpoints"]) if first else {}
        )
        failure = diag.get("failure") or (diag.get("plan_status") if not pool else None)
        summaries = []
        for rank, idx in orders.items():
            scores = [metrics[i] for i in idx]
            best = next((i + 1 for i, m in enumerate(scores) if m["exact"]), 0)
            summaries.append(
                (
                    rank,
                    [int(0 < best <= k) for k in (1, 2, 3)]
                    + [round(scores[0]["f1"], 9) if scores else 0.0, best, idx[0] if idx else -1],
                )
            )
        m = metrics[0] if metrics else {}
        summary = dict(
            timing=info,
            precision=m.get("overlap", 0) / max(1, m.get("predicted", 0)),
            recall=m.get("overlap", 0) / max(1, gold.total()),
            cand_hash=hashlib.sha256(
                json.dumps([q for q, _, _ in trace["attempted"]]).encode()
            ).hexdigest(),
            d=d,
            p=p,
            id=key,
            arm=arm,
            split=split(item["question"]),
            scores=dict(summaries),
            seconds=elapsed,
            queries=query,
            probes=probe,
            timeouts=attempts.get("execution_timeout", 0),
            execution_errors=attempts.get("execution_error", 0),
            pool=len(pool),
            distinct=len(set(x["answer_sha256"] for x in pool)),
            plan_status=diag.get("plan_status"),
            failure=failure,
            scoped=diag.get("scope_tags", []),
            retrieval=retrieval,
            counts=dict(trace["counts"]),
            attempts=dict(attempts),
            sources=[[ix.ids_by_url[e] for e in b["sources"]] for b in passes],
            names=[b["name_hits"] for b in passes],
            retry=passes[1]["reason"] if len(passes) > 1 else None,
            required=[ix.ids_by_url.get(e, -1) for e in ref["endpoints"]],
            answers=[r["answer_sha256"] for r in pool],
            compiled=sum(b.get("compiled", 0) for b in passes),
            untried=len(
                set(q for q, _ in trace["compiled"]) - set(q for q, _, _ in trace["attempted"])
            ),
        )
        # Single record contains full compiled SPARQL of every attempt, provenance and score channels.
        for x in pool:
            x["endpoint_exact"] = int(set(x["endpoints"]) == set(ref["endpoints"]))
        summary["endpoint_pool"] = any(x["endpoint_exact"] for x in pool)
        summary["ep_order"] = {
            k: (pool[v[0]]["endpoint_exact"] if v else 0) for k, v in orders.items()
        }
        detail = dict(
            d=d, p=p, id=key, arm=arm, orders=orders, pool=pool, attempts=trace["attempted"]
        )

        def pack(x):
            return zlib.compress(
                json.dumps(
                    x,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=lambda a: a.item() if isinstance(a, np.generic) else list(a),
                    allow_nan=False,
                ).encode(),
                2,
            )

        return pack(summary), pack(detail), summary["timeouts"]
    finally:
        study.hooks.trace = None


def jobrun(job):
    try:
        return one(job)
    except Exception:
        import traceback

        return None, traceback.format_exc(), 0
