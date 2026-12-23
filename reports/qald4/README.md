# QALD-4 Biomedical

[Overview](../../README.md) · [Transfer study](../transfer/README.md) · [Scores by question](scores.csv) · [Split metrics](accuracy.csv) · [Paired tests](paired.csv)

**Question.** How often does each system return exactly the requested values across DrugBank, Diseasome and SIDER, and how much model inference does it use?

We used the [QALD-4 release](https://github.com/ag-sc/QALD/tree/7a43e2b99a523f74377c317630f5ec55a6d8c1cf/4) and represented the three RDF sources as separate named graphs. This is a local federation simulation. We evaluated 25 training questions and 25 test questions, keeping their split-qualified identifiers separate. The combined score describes all 50 questions. We developed recovery after examining errors on this benchmark, so even the test split is exploratory.

## Local answer comparison

The Joint row uses the timed repeat of the recovery configuration. Each system used GPT-6.2 Sol with high reasoning effort. We applied a 15-second limit to the final local query and counted all 50 questions, including failures.

| System | Train strict | Test strict | Strict exact | Strict macro P / R / F1 | First-column exact | First-column macro F1 |
|:--|--:|--:|--:|--:|--:|--:|
| Joint + recovery | 12/25 | 12/25 | 24/50 (48%) | 57.82 / 52.69 / 52.52 | 24/50 (48%) | 52.52 |
| SPARQL-MCP | 2/25 | 1/25 | 3/50 (6%) | 6.00 / 6.00 / 6.00 | 22/50 (44%) | 49.35 |
| Agentic-FedSPARQL | 2/25 | 1/25 | 3/50 (6%) | 6.00 / 6.00 / 6.00 | 18/50 (36%) | 38.24 |

![Strict and first-column scores alongside thousands of model tokens per question](../figures/qald4.svg)

[Vector PDF](../figures/qald4.pdf). The two markers for Joint coincide in value. Across the external systems, the treatment of extra columns changes the conclusion substantially.

**Strict scoring** compares sets of typed scalar answers. Every SELECT row must have exactly one bound variable. An extra unbound variable is harmless. A URI and its display label are different answers. We normalize strings to NFC, compare numeric values as decimals and handle Boolean answers explicitly. String language tags are ignored. Duplicate values count once. Invalid shapes, timeouts and missing predictions receive zero. An empty reference requires a successful empty prediction.

**First-column scoring** compares the set of values bound to the first declared variable, ignoring other columns and rows with that variable unbound. We never choose a column by consulting the gold answers. This diagnostic credits 19 additional MCP questions and 15 additional Agentic questions. A query that also returns a descriptive label may identify the correct entities while violating the scalar output contract. These are our adapted benchmark scores, independent of each paper's original evaluation protocol.

**Paired comparisons.** The repeat won/lost 21/0 strict comparisons against MCP and 22/1 against Agentic. For the first column those counts were 8/6 and 10/4 (two-sided exact McNemar p = 0.791 and 0.180). The data provide little evidence of a first-column advantage. Tests are exploratory and unadjusted. Each question changes a combined score by two percentage points.

## What was executed

- **Joint** starts with one LLM-A Prompt V2 plan, then deterministic grounding, constraints, search and execution. The [recovery selector](selector.py) combines the native pool with graph-supported alternatives. The repeat logged 55 probes on 11 questions. Details are in the [architecture notes](../../GROUNDING_AND_EVALUATION.md).
- **[SPARQL-MCP](https://github.com/semantisch/sparql-mcp-evaluation/tree/2a8abc9e93e47a26c94fd967ecd7e500e9f7daf7)** explored over HTTP using [MCP tools](https://github.com/semantisch/sparqlmcp/tree/980e9ff2cf8359aadc06cbf8cfef13d1870a529f) and a ten-turn cap. We replayed 49 submitted queries locally, with 46 successes and three timeouts. One question lacked a submission. The original HTTP run scored 4/50 strict and 23/50 first-column. It is excluded from the local tables.
- **[Agentic-FedSPARQL](https://github.com/GabrieleT0/Agentic-FedSPARQL/tree/771fb9793246f734e8f126d681b0ce83a5b68f6a)** used local exploration and validation with its multi-agent discovery, schema and query-building stages. It completed 47 final queries, timed out once and selected no query twice. The exploratory executor allowed 1,000 seconds per attempt and up to five transient attempts.

The systems had different prompts, source discovery, retries and candidate budgets. Only the final replay used a common local execution setting, with separate translation adapters. No live network performance claim follows from these scores.

## Inference and latency

| System | Model calls | Total tokens | Estimated USD | USD without cache | Mean s | Median s |
|:--|--:|--:|--:|--:|--:|--:|
| Joint + recovery | 50 | 320,753 | 0.372 | 0.748 | 23.90 | 14.98 |
| SPARQL-MCP | 194 | 5,829,031 | 10.512 | 13.110 | 95.41 | 63.09 |
| Agentic-FedSPARQL | 380 | 2,750,614 | 5.868 | 6.699 | 294.02 | 112.22 |

[Per-call tokens](usage.csv) · [Per-question times](latency.csv) · [Resource summary](resources.csv)

The study estimates API-equivalent inference cost. It excludes hardware, indexing and subscription fees. For each call, subtract cached input from total input. Apply USD 2 / 0.10 / 10 per million uncached input, cached input and output tokens respectively. Above 272,000 input tokens per call use 4 / 0.20 / 15. Reasoning is already included in output. The no-cache estimate prices all input at the uncached rate. Joint reuses the same 50 planning calls across configurations.

Joint latency is **reconstructed** from saved planning time (8.07 s), fresh downstream wall time (15.08 s, including 14.66 s in candidate execution) and final replay (0.75 s). Stage timers nest. The other means describe recorded active agent runs, including MCP's HTTP exploration and final HTTP execution. Agentic spent 7,678 s on test:20 alone. Compare the medians alongside the means. These measurements do not establish a controlled speedup.

## Reproducibility and run variation

The initial recovery replay (E13) scored 22/50. In the timed repeat, test:15 and train:25 returned correct answers with unchanged query text after previously timing out. Two other queries changed, without changing their correctness. No correct answer was lost. The repeat completed 43 final queries with zero final timeouts and seven missing queries. The original local control scored 11/50 strict. The repeat used an isolated query cache and a different runtime environment. The observations cannot isolate the cause of the variation.

Run `python reports/audit.py` at the repository root. The script checks the selected query for every repeat question and independently scores the saved bindings. Use `--write` to rebuild the four derived tables.

| File | Contents |
|---|---|
| [answers.jsonl.gz](answers.jsonl.gz) | Questions, scalar references derived from the official XML, query text, local status and RDF results. Endpoint addresses refer to the study's local services. |
| [candidates.jsonl.gz](candidates.jsonl.gz) | Repeat plans, native queries with base scores and ordered probes with method and nonempty flags. Selection runs before scoring. |
| [accuracy.csv](accuracy.csv), [scores.csv](scores.csv) | Fractions in [0, 1]. Joint denotes the control, E13 the frozen recovery run, Repeat the timed run. MCP and Agentic denote local final replay. |
| [paired.csv](paired.csv) | Wins and losses from the perspective of the first named system. |
| [usage.csv](usage.csv), [latency.csv](latency.csv) | Joint denotes shared planner usage and repeat timing. Each model invocation appears once, including retries. |

The release supports offline selection and rescoring. Recreating discovery, graph execution and agent conversations requires the original external environments. The source audit archive had SHA-256 `2999e70200a3da3d7ea9950ca9516ada030f442494b61b36cb0c438d18c9e0ed`.
