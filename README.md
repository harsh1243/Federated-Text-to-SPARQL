# Federated Text-to-SPARQL

Given a question, a planner writes an abstract SPARQL skeleton. A shared solver called **Joint** selects RDF endpoints, binds schema terms, checks joins and ranks the queries that return answers. The resulting queries contain explicit `SERVICE` clauses.

[Evaluation report](reports/README.md) · [Architecture](GROUNDING_AND_EVALUATION.md) · [Reproduction guide](START_HERE.md) · [Ablation protocol](reports/ABLATIONS.md)

## Results on the frozen cohorts

Both planners use the same downstream solver. Top-1 measures exact execution answers. The higher ranks count a question once if any candidate through that rank answers it exactly.

| Benchmark | Planner | Correct at rank 1 | Exact@1 | Exact@2 | Exact@3 | Macro F1@1 |
|:--|:--|--:|--:|--:|--:|--:|
| FKGQA | Qwen 4B · step 2025 | 368 / 800 | 46.00% | 52.75% | 54.50% | 52.28% |
| FKGQA | LLM-A · Prompt V2 | 399 / 800 | 49.88% | 56.62% | 59.00% | 56.90% |
| Spider4FedSPARQL | Qwen 4B · step 2025 | 576 / 1,420 | 40.56% | 46.62% | 49.23% | 43.68% |
| Spider4FedSPARQL | LLM-A · Prompt V2 | 599 / 1,420 | 42.18% | 47.18% | 49.86% | 46.34% |

![Paired bars compare exact execution accuracy and macro F1 by planner on each benchmark.](reports/figures/performance.svg)

LLM-A answered 31 more FKGQA questions and 23 more Spider4FedSPARQL questions correctly at rank one. Both benchmarks informed system development. Treat these as descriptive results on the released cohorts.

## Verify the numbers

From a clean checkout, run the following with Python 3.11 or newer. This audit uses the standard library and requires no API key, GPU or model download.

```sh
python verify_results.py
```

The verifier checks artifact hashes, cohort membership, top-three answer signatures against the references, first-answer overlap counts, stage times and all **84 paired comparisons**. The [report](reports/README.md) covers 97,680 recorded evaluations across two planners and two benchmarks. These include 4,440 control evaluations and 93,240 matched removals.

## Run a prediction

The repository includes both sets of planner outputs, local graph snapshots and the MiniLM encoder. The first prediction prepares a local graph store and a neutral search index. Start with the smaller FKGQA collection.

```sh
python -m pip install -r requirements.txt
python predict.py fkgqa --planner Qwen --id battle_death_q254_v1
python predict.py fkgqa --planner LLMA --id battle_death_q254_v1
```

[Run both planners and all removals](START_HERE.md) or [read the planner specifications](plans/README.md). The downstream pipeline needs no generative model calls. Runtime measurements cover **T2–T6**, starting from saved plans and executing over local named graphs. Planner generation and live network latency are outside the timing boundary.
