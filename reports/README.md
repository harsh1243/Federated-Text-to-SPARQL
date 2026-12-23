# Evaluation report

[Repository](../README.md) · [All removals](ABLATIONS.md) · [Metrics CSV](metrics.csv) · [Timings CSV](timing_ms.csv) · [Paired tests](paired.csv)

[Recovery under a fixed query budget](transfer/README.md) · [QALD-4 Biomedical comparison](qald4/README.md)

This report covers the default Joint solver. The two linked experiments evaluate recovery under different candidate budgets. Their observations are separate from the ablation totals below.

## Answer quality

Scores are percentages. Exact@k counts a hit through rank k. Macro F1 uses the first retained answer only. The pool column gives the fraction with an exact match anywhere in the executed, retained pool. It is an oracle bound for reordering those candidates alone. Endpoint EM compares the first candidate's endpoint set with the annotated set.

| Benchmark | Planner | Hits | Exact@1 | Exact@2 | Exact@3 | Macro F1 | Pool | Endpoint EM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FKGQA | Qwen 4B | 368/800 | 46.00 | 52.75 | 54.50 | 52.28 | 57.50 | 62.00 |
| FKGQA | LLM-A V2 | 399/800 | 49.88 | 56.62 | 59.00 | 56.90 | 60.88 | 63.00 |
| Spider4FedSPARQL | Qwen 4B | 576/1420 | 40.56 | 46.62 | 49.23 | 43.68 | 51.62 | 51.06 |
| Spider4FedSPARQL | LLM-A V2 | 599/1420 | 42.18 | 47.18 | 49.86 | 46.34 | 52.54 | 52.32 |

![Answer accuracy and macro F1](figures/performance.svg)

[Figure 1 · PDF](figures/performance.pdf). On Spider, the two planners differ by 23 exact first answers. Across their full retained pools the difference narrows to 13 questions.

## Where correct answers are lost

The last four columns partition the cohort. A later hit indicates a ranking opportunity. A nonempty miss can arise from a faulty plan, grounding, search limits or execution. These outcome counts do not identify a unique cause.

| Benchmark | Planner | Correct first | Correct later | Nonempty miss | Empty pool |
|---|---|---:|---:|---:|---:|
| FKGQA | Qwen 4B | 368 | 92 | 283 | 57 |
| FKGQA | LLM-A V2 | 399 | 88 | 278 | 35 |
| Spider4FedSPARQL | Qwen 4B | 576 | 157 | 570 | 117 |
| Spider4FedSPARQL | LLM-A V2 | 599 | 147 | 552 | 122 |

## Questions requiring multiple endpoints

The subset requires at least two distinct endpoints in the reference. The 800 FKGQA questions include 192 single-endpoint cases. All 1,420 eligible Spider questions satisfy the multi-endpoint criterion. The [cohort manifest](../study/data/spider/cohort.json) lists the 21 excluded IDs from the original 1,441.

| Benchmark | Planner | Hits | Exact@1 | Macro F1 |
|---|---|---:|---:|---:|
| FKGQA | Qwen 4B | 265/608 | 43.59 | 50.94 |
| FKGQA | LLM-A V2 | 290/608 | 47.70 | 55.84 |
| Spider4FedSPARQL | Qwen 4B | 576/1420 | 40.56 | 43.68 |
| Spider4FedSPARQL | LLM-A V2 | 599/1420 | 42.18 | 46.34 |

## Query time under parallel load

Each duration is elapsed time inside one prediction in milliseconds, with 32 persistent CPU workers sharing the machine. Heavy-tailed execution makes the median and the upper percentiles informative. Do not divide these durations by 32. T1 generation, index construction, queueing, scoring and remote endpoint latency are excluded.

| Benchmark | Planner | Mean | Median | P95 | P99 | Mean calls | Timeouts | Questions with timeout | Query errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FKGQA | Qwen 4B | 478.52 | 257.58 | 809.91 | 2670.45 | 9.07 | 4 | 3 | 117 |
| FKGQA | LLM-A V2 | 506.16 | 252.06 | 962.29 | 4758.29 | 9.22 | 2 | 2 | 0 |
| Spider4FedSPARQL | Qwen 4B | 1381.83 | 442.30 | 2949.53 | 31701.13 | 9.58 | 34 | 12 | 176 |
| Spider4FedSPARQL | LLM-A V2 | 1933.79 | 466.07 | 4720.59 | 55017.49 | 9.74 | 73 | 30 | 98 |

Calls include execution and witness probes. Timeouts and errors are attempt counts. A question can incur several failures and still return a correct answer. All eligible questions remain in the denominator.

### Mean time by stage (ms)

| Benchmark | Planner | T2 retrieval | T3 grounding | T4 compilation | T5 execution | T6 ranking | Other |
|---|---|---:|---:|---:|---:|---:|---:|
| FKGQA | Qwen 4B | 103.35 | 131.35 | 15.04 | 224.21 | 2.55 | 2.03 |
| FKGQA | LLM-A V2 | 98.55 | 126.65 | 15.93 | 260.08 | 2.73 | 2.22 |
| Spider4FedSPARQL | Qwen 4B | 149.90 | 267.95 | 25.14 | 932.17 | 2.97 | 3.69 |
| Spider4FedSPARQL | LLM-A V2 | 151.62 | 283.32 | 27.32 | 1464.59 | 3.08 | 3.86 |

![Median to 95th percentile by stage and planner](figures/latency.svg)

[Figure 2 · PDF](figures/latency.pdf). Each filled symbol marks the median and the end cap marks P95. Total includes control flow. Quantiles cannot be added across stages. The logarithmic scale shows the long execution tail without obscuring compilation.

The [throughput log](throughput.csv) measures completed evaluations per wall-clock second, separately by phase. The 64 control preflight cases were reused in the 4,440 control observations. The remaining 4,376 controls ran at 21.19 evaluations per second.

## Interpretation and data dictionary

- The [paired ablations](ABLATIONS.md) test one removal at a time against Joint. The underlying graph, question IDs and plan set stay paired. Results are conditional on this pipeline.
- [metrics.csv](metrics.csv) includes full cohorts, descriptive development and check partitions, and the multi-endpoint subset. The development and check partitions share earlier architecture exploration. Neither is an independent external test.
- [timing_ms.csv](timing_ms.csv) stores all seven time channels for every eligible configuration. The stage named `seconds` denotes total duration and its aggregate columns are in milliseconds.
- [records](records) contains compressed question-level CSVs. Each arm has ID, first exact rank (zero means none), F1, retained pool size, execution and probe counts, timeouts, errors, endpoint equality, failure code and timings in seconds rounded to seven decimals. Signature files retain normalized answer digests at ranks 1–3 and first-answer overlap and size. These allow verification without executing the solver. They do not contain raw result rows.
- [completeness.csv](completeness.csv) records eligible and unavailable cells. Four cells have no indexed sameAs edges. The other 88 cells cover 97,680 evaluations. Reported metrics come from the completed run. A replay may differ with CPU scheduling, library versions or timeouts.
- Regenerate the figures with `python reports/figures.py` and this document with `python reports/tables.py`. The figures are available as scalable SVG and PDF. The verification script uses unrounded source tables.
