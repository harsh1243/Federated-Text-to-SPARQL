# How Joint constructs a federated query

[Overview](README.md) · [Results](reports/README.md) · [Run the code](START_HERE.md)

```mermaid
flowchart TD
  Q[Question] --> P[Qwen 4B or LLM-A]
  P --> S[Saved abstract plan]
  S --> R[Retrieve endpoints and schema terms]
  I[Neutral RDF index and MiniLM] --> R
  R --> G[Assign roles and find join paths]
  G --> C[Compile SERVICE queries]
  C --> E[Execute on local named graphs]
  E --> B{Retry warranted and budget available?}
  B -->|Once| R
  B -->|Finish| A[Rank surviving answers]
  A --> O[Ordered SPARQL candidates]
```

## T1 · Planning

Each planner takes the question and proposes a schema-independent skeleton plus JSON descriptions of classes, properties and entities. A variable such as a predicate slot describes a role before its concrete IRI is known. [Frozen plans](plans/README.md) separate generation from the grounding experiments. A change of planner changes the input plan. Every later step is shared.

## T2 · Retrieval and source selection

[Graph preparation](joint/assets.py) builds an endpoint index from RDF snapshots with local type preference, no identity-conflict lookup and no curated synonym map. The solver uses catalog terms, observed values and graph support. It does not receive parent-shard labels. Endpoint names and terms can still reveal domain information.

The [Joint policy](joint/policy.py) forms an endpoint token profile and weights a token occurring in *n* of *N* endpoints by log((1+N)/(1+n)) + 0.1. Source coverage is the fraction of weighted in-vocabulary question terms matched by the profile. The source affinity combines 0.60 normalized retrieval score with 0.40 coverage. Neighbor support contributes 0.38 times the strongest supported adjacent affinity. The proposal step preserves the initial seeds, inserts high-scoring alternatives, deduplicates and clips to the pass budget.

## T3 · Grounding and constrained search

[Option generation](study/engine/improved_grounding.py) considers compatible classes, fields, literal anchors and paths through the graph. It checks shared variables, entity compatibility, repeated slots, available routes and evidence for relation direction. Arc pruning removes assignments without support. Beam search retains competing assignments. The [scope handler](study/engine/logical_scopes.py) tracks nested query structure.

Joint applies the upgraded field scorer even in the fast pass. It adds 0.32 times the dense predicate signal for the role and variable object, when present. Table placement adds 0.52 times the strongest source coverage for that placement. Structural evidence and these soft preferences play different roles. A high score cannot create a missing edge.

## T4 · Compilation

The [compiler](study/engine/compiler.py) maps logical roles to physical classes, properties and named endpoints. It emits explicit SERVICE groups, shared variables and the applicable filters and operators. Each compiled candidate gains 0.52 times a joint endpoint score. This score combines weighted union coverage, 0.22 mean individual coverage and 0.32 mean strongest within-set link support. This adjustment enters the candidate quality channel before ranking.

## T5 and T6 · Execution, retry and ranking

The [executor](study/engine/s4_final_eval.py) evaluates the federated query locally after mapping registered services to named graphs. A supervised process enforces time limits. Empty results do not enter the retained pool. A timeout on one candidate does not erase a different valid answer. The [ranking code](study/engine/improved_pipeline.py) combines fit, structure, quality and witness signals, ranks distinct answer signatures before repeats and returns up to three candidates. The study retains the full pool for diagnostics. The reference answer is loaded for scoring after candidate ordering.

| Budget | Initial pass | Expanded retry |
|---|---:|---:|
| Seed + linked endpoints | 24 + 24 | 36 + 28 |
| Name hits / fields / paths | 8 / 3 / 2 | 16 / 5 / 4 |
| Beam / assignments / variants | 40 / 22 / 8 | 56 / 30 / 12 |
| Templates | 128 | 128 |
| Execution budget | 8 | 6 |

Retry is conditional. Weak anchors, weak grounding, conflicting answers and absent candidates can trigger a second pass. Conflicting answers retain the initial source cap. The total cap is 14 calls including probes, with 15 seconds per query and a 55-second question budget. See [configuration](study/engine/improvement_config.py) and [instrumentation](joint/worker.py).

## Scoring boundary

The [normalizer](study/engine/s4_answer_metrics.py) canonicalizes RDF terms and sorts values within a row before hashing. Output variable names and column order therefore do not affect the score. Row order is ignored. FKGQA counts duplicate rows, while Spider4FedSPARQL uses sets. For a predicted answer P and reference G, F1 is twice the overlap divided by the sum of their sizes, averaged over questions. References are nonempty. A question with no retained candidate contributes zero. Answer equality is not proof of query equivalence, especially for aggregates and coincidentally equal values.

The [ablation report](reports/ABLATIONS.md) distinguishes lost graph connectivity from ranking effects. No answer adjudicator, post-hoc plan repair or generative reranker participates in this release.
