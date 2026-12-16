# Deterministic pipeline improvements

The improved mode accepts the same question and frozen plan as the published mode. It uses the same endpoint snapshots, MiniLM encoder, answer normalization, and scoring cohorts. The published entry point still defaults to `complete`. See [reproduction commands](REPRODUCE_IMPROVED.md).

| Feature switch | Implementation |
| --- | --- |
| `joint_options` | Heap search over field and relationship choices for each beam assignment. Penalties are measured relative to the top choice already included in the assignment score. Repeated predicate slots must keep the same directed binding. Per-slot relationship scores use the current relation description. |
| `adaptive_retry` | Retry once when groundings are missing or weak, or candidates with similar scores disagree. The first pass can return rows and still trigger retry. Preserve completed candidates and deduplicate physical queries across passes. |
| `full_pool_rerank` | Rank every surviving executed query before selecting Top‑3. The heuristic uses schema evidence, role and name fit, original proposal score, coverage and path length. Record features for offline replay. Take the highest-scored query first and prefer distinct answer signatures at later ranks. |
| `adaptive_retrieval` | Combine BM25 and MiniLM with per-slot weights based on lexical coverage. Start name lookup with normalized exact or phrase hits and use a conservative token fallback. RDF alias fields visible in the existing literal index can contribute lookup hits. Source selection continues to reserve space for rare schema roles and follows observed endpoint links. |
| `soft_parent` | Apply a small ranking bonus when observed relations use multiple endpoints mapped to the same registered parent. Parent metadata is optional. Candidates spanning different parents remain eligible. |
| `entity_aware` | Use an optional, bounded local witness query on selected graphs for an anchored positive plan. Use the result as a soft signal. Skip complex scopes and retain unknown status if a probe fails or times out. |
| `scope_aware` | Track graph groups and triple offsets, solve groups independently with inherited outer-role hints, then compile original OPTIONAL, UNION, EXISTS, NOT EXISTS, MINUS and subquery text around the grounded triples. Preserve projected expressions and correlation. Respect selected typed literals, ordering and modifiers in scoped rendering. |

All seven flags are active in `improved_v1`. Each flag can be evaluated alone or omitted using `improved_without_<feature>`. The branch has no trained reranker because independent labeled candidate pools were unavailable. `rank_pool` accepts an optional local scoring function on the recorded features.

Inference never uses reference answers or annotations. The study computes answer metrics, retrieval coverage and candidate survival after candidates are ranked. Benchmark mode follows the released protocol by selecting non-empty candidates. The inference entry point also supports successful empty relations. Boolean false and a count of zero each have one row.

## Remaining semantic limits

The group parser supports the planner's explicit triple patterns. Ambiguous shorthand, property paths supplied by the planner, native ASK, and plans with missing schema slots are outside the scoped mode. The engine preserves unknown scoped patterns by declining to invent a replacement. Its evidence is local to the selected endpoints and can miss valid physical realizations. It does not hard-prune based on sampled instance evidence or assert universal absence. The simple-plan path retains the legacy projection and value repairs. The tests cover specific end-to-end constructs and do not establish full SPARQL conformance.

The study is a paired retrospective comparison on both documented benchmark cohorts. Headline exact-match values are execution-answer matches. Performance on unrelated federations requires separate held-out evidence.
