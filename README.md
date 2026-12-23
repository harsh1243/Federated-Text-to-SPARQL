# Federated Text-to-SPARQL

**Joint** translates a natural-language question into a SPARQL query with explicit `SERVICE` clauses. A planner proposes an abstract query. The solver retrieves schema terms, assigns sources and joins, executes candidate queries and ranks distinct answers. The same downstream implementation accepts either planner.

[Architecture](GROUNDING_AND_EVALUATION.md) · [Reproduction](START_HERE.md) · [Results and timing](reports/README.md) · [Ablations](reports/ABLATIONS.md) · [Recovery transfer](reports/transfer/README.md) · [QALD-4](reports/qald4/README.md)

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
- **[Biomedical evaluation](reports/qald4/README.md).** On QALD-4, Joint with additional recovery probes returned the exact scalar answer set on **24/50** questions in a timed repeat, including **12/25** test questions. This exploratory configuration was developed after inspecting failures and has a larger search budget. The figure shows why the definition of a correct answer matters.

![QALD-4 accuracy under two scoring rules and model tokens per question](reports/figures/qald4.svg)

## Verify the results

Run from a clean checkout with Python 3.11 or newer. Both commands use only the standard library and saved records.

```sh
python verify_results.py
python reports/audit.py
```

The first command checks the Joint release and its 84 paired ablations. The second checks 4,440 recovery predictions against existing references and reproduces the biomedical selection, accuracy, paired tests and token costs. See [what can be reproduced](START_HERE.md#5-review-the-additional-studies) for scope and limitations.

## Run a prediction

The repository includes both sets of planner outputs, local graph snapshots and the MiniLM encoder. The first prediction prepares a local graph store and a neutral search index. Start with the smaller FKGQA collection.

```sh
python -m pip install -r requirements.txt
python predict.py fkgqa --planner Qwen --id battle_death_q254_v1
python predict.py fkgqa --planner LLMA --id battle_death_q254_v1
```

[Run both planners and all removals](START_HERE.md) or [read the planner specifications](plans/README.md). The downstream pipeline needs no generative model calls. For these two benchmarks, runtime measurements cover **T2–T6**, starting from saved plans and executing over local named graphs. Planner generation and live network latency are outside the timing boundary.
