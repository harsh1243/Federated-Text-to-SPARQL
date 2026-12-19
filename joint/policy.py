from assets import *
from dataclasses import replace
from contextlib import ExitStack
from unittest.mock import patch
from itertools import combinations
import improved_pipeline as ip, improved_grounding as ig, hybrid_retrieval as hr
import math, inspect, textwrap
import s4_endpoint_grounder as eg

HOOK = {
    "C2_no_field_prune": "no_class",
    "C3_relax_entity": "no_entity",
    "C6_class_range": "no_live",
    "C8_no_sameAs": "no_sameas",
    "C_arc": "no_arc",
    "C_cross_ref": "no_cross_ref",
}
PHASES = [
    ("Joint control", ["Joint"]),
    (
        "Source and field contributions",
        ["A1_no_source_module", "A2_no_field_upgrade", "A3_no_shortlist_injection"],
    ),
    (
        "Search and graph evidence",
        ["C_cross_ref", "C9_greedy", "C10_no_soft_table", "C3_relax_entity"],
    ),
    (
        "Placement, proposals and retry",
        ["A4_no_source_placement", "A5_no_endpoint_quality", "A6_first_pass"],
    ),
    (
        "Relation and property tests",
        ["C1_no_type_score", "C4_no_direction", "C7_one_hop", "C_no_predicate_fit"],
    ),
    (
        "Binding and pruning",
        ["C5_no_repeat_check", "C6_class_range", "C2_no_field_prune", "C_no_anchor_score"],
    ),
    ("Sample evidence and arcs", ["C_numeric", "C_condition", "C_arc"]),
    ("Identity links", ["C8_no_sameAs"]),
]
CORE = A = [a for _, group in PHASES for a in group]
assert len(set(A)) == len(A) == 23
SWEEP = []


def applicable(d, a):
    if a != "C8_no_sameAs":
        return True
    with sqlite3.connect(clean_path(d).as_uri() + "?mode=ro", uri=True) as db:
        return (
            db.execute("select 1 from edge where predicate=? limit 1", (study.SAME_AS,)).fetchone()
            is not None
        )


assert ig.D is cleaned
tokens = cleaned.words


def field_signal(cat, slot, obj, uri):
    pos = cat.positions.get(uri)
    if pos is None:
        return 0.0
    text = slot + (" " + obj if obj.startswith("?") else "")
    return float(cat.channels(text)[1][pos])


def custom_fields(relaxed=False):
    fn = ig.OptionGrounder.fields_for
    src = textwrap.dedent(inspect.getsource(fn))
    i = src.index("    if self.budget.fields == 3 and not self.preserve_semantics:")
    src = src[:i] + src[src.index("    key = var, table", i) :]
    assert src.count("score = lexical +") == 1
    src = src.replace(
        "score = lexical +",
        "score = .32 * field_signal(ev.index.catalogs['predicate'],slot,obj,uri) + lexical +",
    )
    if relaxed:
        old = "if requested is not None and bound is None:\n                    continue"
        assert old in src
        src = src.replace(old, old.replace("continue", "bound = str(requested)"))
    ns = dict(fn.__globals__, field_signal=field_signal)
    exec(src, ns)
    return ns["fields_for"]


fields = custom_fields()


def prepare(ix):
    if hasattr(ix, "refine_profiles"):
        return
    ix.refine_profiles = {
        ep: frozenset().union(*(tokens(s) for s in ix.terms[ep])) for ep in ix.endpoints
    }
    freq = Counter(t for ts in ix.refine_profiles.values() for t in ts)
    ix.refine_idf = {t: math.log((1 + len(ix.endpoints)) / (1 + n)) + 0.1 for t, n in freq.items()}
    ix.refine_links = defaultdict(dict)
    for (n, p, ep, target), nrows in sorted(ix.edge_support.items()):
        a, b = ix.nodes[n][0], ix.nodes[target][0]
        fit = min(1.0, nrows / max(1, ix.route_support[n, p, ep])) * min(1.0, math.log1p(nrows) / 3)
        for l, r in [(a, b), (ep, b), (a, ep)]:
            if l != r:
                ix.refine_links[l][r] = ix.refine_links[r][l] = max(
                    fit, ix.refine_links[l].get(r, 0.0)
                )


def evidence(ix, question):
    prepare(ix)
    w = {t: ix.refine_idf[t] for t in tokens(question) if t in ix.refine_idf}
    total = sum(w[t] for t in sorted(w)) or 1
    scores = {
        e: sum(w[t] for t in sorted(ts & w.keys())) / total for e, ts in ix.refine_profiles.items()
    }

    @lru_cache(None)
    def joint(urls):
        nodes = sorted({ix.ids_by_url[u] for u in urls})
        if not nodes:
            return 0.0
        cover = set().union(*(ix.refine_profiles[n] for n in nodes))
        hit = sum(w[t] for t in sorted(cover & w.keys())) / total
        strength = sum(
            max((ix.refine_links[n].get(m, 0.0) for m in nodes if m != n), default=0.0)
            for n in nodes
        ) / len(nodes)
        return hit + 0.22 * sum(scores[n] for n in nodes) / len(nodes) + 0.32 * strength

    return scores, joint


def variant(fn, *subs):
    src = textwrap.dedent(inspect.getsource(fn))
    for a, b in subs:
        assert a in src, a
        src = src.replace(a, b)
    src = src.replace("super()", "super(OptionGrounder,self)")
    ns = dict(fn.__globals__)
    exec(src, ns)
    return ns[fn.__name__]


# Clock transitions partition the prediction call. Proposal materialization belongs to grounding.
def compile_meter():
    f = variant(
        ip.compile_pass,
        (
            "proposals = sorted(source, key=lambda row: -row[0])",
            'proposals = sorted(source, key=lambda row: -row[0])\n    mark("T4")',
        ),
    )
    return f


comp = compile_meter()
pred = variant(
    ip.predict_improved,
    ("for pass_number in (0, 1):", "for pass_number in passes_to_run:"),
    (
        "total_exec = FAST.executions if matched else FAST.executions + RETRY.executions",
        "total_exec = limit_total",
    ),
    (
        "if reason is None or perf_counter()",
        'if force_retry: reason="forced"\n            if reason is None or perf_counter()',
    ),
    (
        "tick = perf_counter()\n        if pass_number",
        'mark("T2")\n        tick = perf_counter()\n        if pass_number',
    ),
    ("compiled = compile_pass(", 'mark("T3")\n            compiled = compile_pass('),
    (
        "for i, candidate in enumerate(execution_order(compiled)):",
        'mark("T4")\n        for i, candidate in enumerate(execution_order(compiled)):\n            mark("other")',
    ),
    ("candidate['witness'] = 'unknown'", 'mark("T5")\n            candidate["witness"]="unknown"'),
    (
        "H.attempt(query, endpoints, status)",
        'mark("T6")\n            H.attempt(query, endpoints, status)',
    ),
    (
        "ranked = rank_pool(pool)\n        reason",
        'mark("T6")\n        ranked = rank_pool(pool)\n        reason',
    ),
    (
        "    ranked = rank_pool(pool)\n    # Keep",
        '    mark("T6")\n    ranked = rank_pool(pool)\n    mark("other")\n    # Keep',
    ),
)
nodir = variant(ig.OptionGrounder.relation_options, ("+ direction +", "+ 0 +"))
unbound = variant(
    ig.OptionGrounder.selections, ("binding.setdefault(slot, actual) != actual", "False")
)
relaxed_fields = custom_fields(True)


def predict(item, ix, ex, arm, d, key):
    times = dict.fromkeys(["T2", "T3", "T4", "T5", "T6", "other"], 0.0)
    state = "other"

    def mark(next_state):
        nonlocal state, tick
        now = time.perf_counter()
        times[state] += now - tick
        state = next_state
        tick = now

    fast, retry = FAST, RETRY
    if arm == "C9_greedy":
        fast = replace(FAST, beam=1, assignments=1, variants=1)
        retry = replace(RETRY, beam=1, assignments=1, variants=1)
    limit = 8 if arm == "A6_first_pass" else 14
    start = tick = time.perf_counter()
    with ExitStack() as st:

        def swap(obj, k, v):
            st.enter_context(patch.object(obj, k, v))

        if arm != "A2_no_field_upgrade":
            swap(
                ig.OptionGrounder,
                "fields_for",
                relaxed_fields if arm == "C3_relax_entity" else fields,
            )
        if arm in ("C1_no_type_score", "C10_no_soft_table"):

            def table(self, var, t, fields, anchors):
                if arm == "C10_no_soft_table":
                    return 0.0
                return (
                    0.48 * self.evidence.relevance[t]
                    + sum(c[0].score - 0.12 * len(c[0].path) for c in fields.values())
                    + sum(x.score for x in anchors)
                )

            swap(ig.OptionGrounder, "table_score", table)
        if arm in ("C_numeric", "C_condition"):
            original_init = ig.OptionGrounder.__init__

            def init(self, *a, **kw):
                original_init(self, *a, **kw)
                if arm == "C_numeric":
                    self.numeric = set()
                else:
                    self.conditions = defaultdict(set)

            swap(ig.OptionGrounder, "__init__", init)
        if arm == "C_no_anchor_score":
            oldscore = ig.OptionGrounder.table_score
            swap(
                ig.OptionGrounder,
                "table_score",
                lambda self, var, t, fields, anchors: oldscore(self, var, t, fields, []),
            )
        if arm == "C_no_predicate_fit":
            cat = ix.catalogs["predicate"]
            score0 = cat.score

            def nofit(*args):
                return 0.0 if state == "T3" else score0(*args)

            swap(cat, "score", nofit)
        if arm == "C4_no_direction":
            swap(ig.OptionGrounder, "relation_options", nodir)
        if arm == "C5_no_repeat_check":
            swap(ig.OptionGrounder, "selections", unbound)
        if arm == "C7_one_hop":
            routes = eg.EndpointEvidence.routes
            swap(
                eg.EndpointEvidence,
                "routes",
                lambda self, a, b: [p for p in routes(self, a, b) if len(p) <= 1],
            )
        retrieve = ig.retrieve
        compile_pass = comp
        if arm != "A1_no_source_module":
            scores, joint = evidence(ix, item["question"])
            weight = 0.52

            def retrieve(index, q, spec, budget, expand_names, **kw):
                def complete(selected, base, literals):
                    if not selected:
                        return selected
                    cap = budget.seeds + budget.linked
                    maxbase = max(1.0, max(base.values(), default=1.0))
                    affinity = {
                        e: 0.6 * base.get(e, 0) / maxbase + 0.4 * scores[e] for e in index.endpoints
                    }

                    def score(e):
                        bonus = max(
                            (v * affinity[n] for n, v in ix.refine_links[e].items()), default=0.0
                        )
                        return affinity[e] + 0.38 * bonus

                    extra = sorted(index.endpoints, key=lambda e: (-score(e), e))[
                        : max(6, cap // 4)
                    ]
                    return list(dict.fromkeys([*selected[: budget.seeds], *extra, *selected]))[:cap]

                return ig.retrieve(index, q, spec, budget, expand_names, complete=complete, **kw)

            if arm == "A3_no_shortlist_injection":
                retrieve = ig.retrieve
            old = ig.OptionGrounder.table_score

            def table(self, var, tab, fs, anchors):
                urls = self.evidence.catalog[tab]["class_urls"]
                return old(self, var, tab, fs, anchors) + weight * max(
                    (scores[ix.ids_by_url[u]] for u in urls), default=0.0
                )

            if arm not in ("A4_no_source_placement", "C10_no_soft_table"):
                swap(ig.OptionGrounder, "table_score", table)
            orig = comp

            def compile_pass(*a, **kw):
                cs = orig(*a, **kw)
                for c in cs:
                    c["quality"] += weight * joint(tuple(sorted(c["endpoints"])))
                return cs

            if arm == "A5_no_endpoint_quality":
                compile_pass = comp
        pred.__globals__.update(
            mark=mark,
            compile_pass=compile_pass,
            FAST=fast,
            RETRY=retry,
            limit_total=limit,
            force_retry=False,
            passes_to_run=(0,) if limit == 8 else (0, 1),
            retrieve=retrieve,
        )
        comp.__globals__.update(mark=mark)
        ret, attempts, diag = pred(
            item,
            ix,
            study.compile_template,
            ex,
            set(FLAGS),
            None,
            require_nonempty=True,
            measure_selector=True,
        )
    mark("other")
    return ret, attempts, diag, dict(seconds=tick - start, cap=limit, **times)


def rank_variants(pool, ix, item):
    return {"original": list(range(len(pool)))}
