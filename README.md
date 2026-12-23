# Federated Text-to-SPARQL

Given a question, **Joint** generates ranked SPARQL queries that join data across RDF sources. A language model describes what the question asks. A deterministic solver finds where the data lives, chooses how to join it and tests the resulting queries.

[Pipeline](#how-the-pipeline-works) · [Worked example](#worked-example) · [Results](#main-results) · [Ablations](reports/ABLATIONS.md) · [QALD-4](reports/qald4/README.md) · [Reproduction](START_HERE.md)

## How the pipeline works

```mermaid
flowchart TB
    Q(["Natural language question"]) --> P["T1 · LLM-A or Qwen<br/>Query skeleton and slots"]
    S(["RDF snapshots"]) --> I[(Endpoint index)]
    S --> D[(Local named graphs)]
    P --> R["T2 · Retrieve sources and terms<br/>Lexical search + MiniLM"]
    I --> R
    R --> G["T3 · Solve constraints<br/>Types, directions and join paths"]
    G --> C["T4 · Compile SPARQL<br/>SERVICE blocks and joins"]
    C --> E["T5 · Execute candidate queries<br/>Keep nonempty results"]
    D --> E
    E -.->|Optional retry| R
    E --> A["T6 · Rank candidate queries<br/>Prefer distinct answers"]
    A --> O(["Up to three ranked queries"])

    classDef io fill:#173653,stroke:#173653,color:#ffffff
    classDef plan fill:#f0edff,stroke:#7460ae,color:#382969
    classDef solver fill:#edf5fc,stroke:#42759e,color:#173852
    classDef data fill:#e8f7f3,stroke:#318479,color:#095349
    class Q,O,S io
    class P plan
    class R,G,C,E,A solver
    class I,D data
```

The dashed arrow returns to retrieval at most once. The planner runs only at T1, so a retry reuses the same plan.

**T1 · Plan the query.** [LLM-A Prompt V2 or Qwen 4B](plans/README.md) receives only the question. It produces a SPARQL skeleton and descriptions of unresolved classes, properties and entities. The same solver handles both planners. The released experiments start from saved plans, so replay requires no model API calls.

**T2–T3 · Find sources and resolve the plan.** The [retriever](joint/policy.py) combines lexical matches, MiniLM embeddings and graph connectivity to shortlist endpoints. The [grounding solver](study/engine/improved_grounding.py) checks which assignments satisfy type, direction and join constraints. It keeps several compatible assignments so an ambiguous phrase can lead to more than one query.

**T4–T6 · Compile, execute and rank.** The [compiler](study/engine/compiler.py) writes explicit `SERVICE` clauses. The [executor](study/engine/s4_final_eval.py) maps each registered service to a local named graph for evaluation. The first pass allows eight query calls. Weak evidence, conflicting answers or an empty pool can trigger one wider search with up to six more calls. The [ranker](study/engine/improved_pipeline.py) scores nonempty candidates and prioritizes distinct answers before repeats.

[Two-source join diagram](GROUNDING_AND_EVALUATION.md#how-two-sources-answer-one-question) · [Architecture, scoring rules and search budgets](GROUNDING_AND_EVALUATION.md)

## Worked example

> How many cars were produced in 1980?

In FKGQA question `car_1_q75_v1`, one source identifies cars and another holds their production years. The planner can express the count before it knows either endpoint.

**Saved LLM-A skeleton**

```sparql
SELECT (COUNT(DISTINCT ?car) AS ?car_count) WHERE {
  ?car a ?car_class .
  ?car ?has_production_year 1980 .
}
```

**Top-ranked query** after grounding, with prefixes for readability

```sparql
PREFIX data: <http://valuenet/ontop/>
PREFIX car:  <http://valuenet/ontop/cars_data#>

SELECT (COUNT(DISTINCT ?car) AS ?car_count) WHERE {
  SERVICE <http://fkg.local/car_1/shard3/sparql> {
    ?car a data:cars_data .
  }
  SERVICE <http://fkg.local/car_1/shard6/sparql> {
    ?car car:year ?year .
  }
  FILTER(STR(?year) = "1980")
}
```

The shared variable `?car` joins the two sources. Seven candidates produced five distinct answers. The top query returned **29 cars**, matching the reference. The service URLs identify local snapshots. The query above abbreviates the RDF type predicate as `a` and renames the generated year variable.

### Replay this example

Use Python 3.12 on Linux in a fresh virtual environment. The first run prepares the graph store and search index. Allow several GB of free disk space.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python predict.py fkgqa --planner LLMA --id car_1_q75_v1
```

The command prints up to three ranked queries, answer signatures and timing data. Switch to `--planner Qwen` to compare plans on the same question. For a new question, [supply a plan file](START_HERE.md#2-rebuild-a-prediction).

## Main results

**Joint is the default for both benchmarks.** Exact@1 measures equality of executed answers. Exact@2 and Exact@3 give credit if any candidate through that rank is correct. Macro F1 measures overlap at rank one. Missing predictions score zero.

| Benchmark | Planner | Correct at rank 1 | Exact@1 | Exact@2 | Exact@3 | Macro F1@1 |
|:--|:--|--:|--:|--:|--:|--:|
| FKGQA | Qwen 4B · step 2025 | 368 / 800 | 46.00% | 52.75% | 54.50% | 52.28% |
| FKGQA | LLM-A · Prompt V2 | 399 / 800 | 49.88% | 56.62% | 59.00% | 56.90% |
| Spider4FedSPARQL | Qwen 4B · step 2025 | 576 / 1,420 | 40.56% | 46.62% | 49.23% | 43.68% |
| Spider4FedSPARQL | LLM-A · Prompt V2 | 599 / 1,420 | 42.18% | 47.18% | 49.86% | 46.34% |

![Paired bars compare exact execution accuracy and macro F1 by planner on each benchmark.](reports/figures/performance.svg)

The 800 FKGQA questions include 608 with multiple reference endpoints. On those 608, LLM-A scores 47.70% and Qwen scores 43.59%. All 1,420 Spider4FedSPARQL references use multiple endpoints. Both benchmarks informed development. Queries run over local named graphs, so timings characterize this execution environment.

## What the experiments show

- **[Component removals](reports/ABLATIONS.md).** Across 97,680 observations, removing cross-endpoint links produces the largest loss. This intervention changes reachability. The report separates it from changes to retrieval, placement and ranking.
- **[Transfer under a fixed cap](reports/transfer/README.md).** A graph-based recovery variant lost 3 and 9 correct answers on FKGQA and 15 and 52 on Spider, respectively for LLM-A and Qwen. Only the Spider Qwen decrease survives correction over four comparisons. Recovery remains experimental.
- **[Biomedical evaluation](reports/qald4/README.md).** Our model answered **24/50 QALD-4 questions (48%)** exactly, including **12/25** test questions. This exploratory run used a larger search budget after error analysis. See the [evaluation protocol](reports/qald4/README.md#what-was-executed).

![QALD-4 accuracy under two scoring rules and model tokens per question](reports/figures/qald4.svg)

## Verify the results

Run from a clean checkout with Python 3.11 or newer. Both commands use only the standard library and saved records.

```sh
python verify_results.py
python reports/audit.py
```

The first command checks the Joint release and its 84 paired ablations. The second checks 4,440 recovery predictions against existing references and reproduces the biomedical selection, accuracy, paired tests and token costs. See [what can be reproduced](START_HERE.md#5-review-the-additional-studies) for scope and limitations.

[Full evaluation and timing report](reports/README.md) · [Run all experiments on the two main benchmarks](START_HERE.md#3-re-execute-the-study)
