# How Joint constructs a federated query

[Overview](README.md) · [Results](reports/README.md) · [Run the code](START_HERE.md)

## How two sources answer one question

In FKGQA question `car_1_q75_v1`, the planner leaves two slots open. The solver finds the class on shard 3 and the production year on shard 6. Both patterns bind the same car identifier.

```mermaid
flowchart TB
    Q(["How many cars were produced in 1980?"])
    Q --> P["Count distinct cars"]
    P --> C["Class slot<br/>?car_class"]
    P --> Y["Property slot<br/>?has_production_year"]
    C --> A[("Shard 3<br/>Car types")]
    Y --> B[("Shard 6<br/>Production years")]
    A --> L["?car a data:cars_data"]
    B --> R["?car car:year ?year"]
    L --> J("Join on ?car")
    R --> J
    J --> F["Filter by year = 1980<br/>COUNT(DISTINCT ?car)"]
    F --> O([29 cars])

    classDef io fill:#173653,stroke:#173653,color:#ffffff
    classDef type fill:#edf5ff,stroke:#3569af,color:#193e77
    classDef year fill:#e7f6f3,stroke:#318479,color:#095349
    classDef op fill:#f3effe,stroke:#7654b6,color:#422479
    class Q,O io
    class A,C,L type
    class B,Y,R year
    class P,J,F op
```

The diagram follows the top-ranked query. Seven candidates produced five distinct answers. This question needed no retry. See the [query skeleton and compiled SPARQL](README.md#worked-example) or the [six-stage pipeline](README.md#how-the-pipeline-works).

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

Retry is conditional. Weak anchors, weak grounding, conflicting answers and absent candidates can trigger a second pass. Conflicting answers retain the initial source cap. The nominal cap is 14 calls. The historical worker recorded probes separately. The policy uses 15 seconds per query and a 55-second question budget. See [configuration](study/engine/improvement_config.py) and [instrumentation](joint/worker.py).

## Scoring boundary

The [normalizer](study/engine/s4_answer_metrics.py) canonicalizes RDF terms and sorts values within a row before hashing. Output variable names and column order therefore do not affect the score. Row order is ignored. FKGQA counts duplicate rows, while Spider4FedSPARQL uses sets. For a predicted answer P and reference G, F1 is twice the overlap divided by the sum of their sizes, averaged over questions. References are nonempty. A question with no retained candidate contributes zero. Answer equality is not proof of query equivalence, especially for aggregates and coincidentally equal values.

The [ablation report](reports/ABLATIONS.md) distinguishes lost graph connectivity from ranking effects. No answer adjudicator, post-hoc plan repair or generative reranker participates in this release.

## Experimental recovery

The prediction entry point above remains unchanged. Two studies test what happens when a plan systematically excludes an interpretation that the graph supports.

### Biomedical search and selection

1. Construct alternatives from graph evidence. Check property compatibility, categories represented by values, literal anchors including observed units, explicit identity links and projection repairs. A general class can leave a modifier unexplained. A compatible property and value provide another interpretation for the solver to test.
2. Execute up to 14 additional alternatives. Keep the probe order, method and nonempty flag. These probes are outside the native search budget.
3. Score each retained native query by adding mean lexical coverage to its base score. For each non-type predicate slot, the selector compares its tokens with the best matching predicate local name on a triple touching the corresponding subject or object. Unmatched slots contribute zero. The parser recognizes the compiler's flat SERVICE fragment.
4. Put supported alternatives in generation order before the sorted native pool. Deduplicate by query text, take the first 14 entries and select the first nonempty one. Re-execute that query separately for final scoring.

The [selector](reports/qald4/selector.py) consumes frozen candidates without access to gold answers. It reproduces the timed repeat's selection. The [biomedical report](reports/qald4/README.md) describes the execution environment, including timeout sensitivity.

### Transfer to FKGQA and Spider4FedSPARQL

The [transfer experiment](reports/transfer/README.md) admits alternatives inside the existing endpoint shortlist and shares the native 8 + 6 budget. An alternative can therefore displace a native candidate. It counts probes and cached executions against the cap. This differs from the extra probe phase above and leaves the main pipeline unchanged.
