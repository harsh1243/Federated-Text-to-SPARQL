# Does recovery transfer under a fixed query budget?

[Overview](../../README.md) · [Control and ablations](../README.md) · [Biomedical study](../qald4/README.md) · [Full metrics](cells.csv)

**Joint remains the default.** We tested whether spending some of its existing search budget on graph-supported alternatives improved exact answers. Recovery lost more correct predictions than it gained in every benchmark and planner pairing.

| Dataset | Planner | Joint | Recovery | Change (pp) | Gained / lost | Holm p |
|:--|:--|--:|--:|--:|--:|--:|
| FKGQA | LLM-A V2 | 399/800 (49.88%) | 396/800 (49.50%) | −0.375 | 4 / 7 | 0.5488 |
| FKGQA | Qwen 4B | 368/800 (46.00%) | 359/800 (44.88%) | −1.125 | 2 / 11 | 0.0674 |
| Spider4FedSPARQL | LLM-A V2 | 599/1,420 (42.18%) | 584/1,420 (41.13%) | −1.056 | 13 / 28 | 0.0674 |
| Spider4FedSPARQL | Qwen 4B | 576/1,420 (40.56%) | 524/1,420 (36.90%) | −3.662 | 6 / 58 | 3.61 × 10⁻¹¹ |

![Paired change in top-one accuracy with 95 percent bootstrap intervals](../figures/transfer.svg)

[Vector PDF](../figures/transfer.pdf). Points are recovery minus Joint, computed before rounding. Lines are unadjusted 95% paired percentile intervals from 10,000 bootstrap draws (seed 20261127). The filled point passes 0.05 after Holm correction across four exact two-sided McNemar tests. The ablation report uses the opposite sign convention for drops.

## Design

We matched the [published control](https://github.com/harsh1243/Federated-Text-to-SPARQL/tree/3589c7c933fa497331eb51929ca9a8cc90d12881) by question, graph snapshot and saved plan. Each of 2,220 questions was evaluated with both planners. Candidate generation used the retrieved endpoint shortlist and observed properties, categories, literals, directed identity links and COUNT projection alternatives. A conservative rewrite combined compatible mandatory SERVICE groups for local execution. Only nonempty candidate answers entered ranking. All missing answers stayed in the denominator.

The port shares the eight initial and six conditional retry slots across candidates, probes and cache hits. The historical control used the same nominal cap but did not apply the tighter witness accounting retroactively. QALD-4 allowed additional probes outside that cap. This study tests the integrated port under a constrained budget. It cannot attribute the change to an individual rule.

## Execution and interpretation

| Dataset | Planner | Recovery macro F1 | Mean calls | Median s | P95 s | Questions with timeout |
|---|---|---:|---:|---:|---:|---:|
| FKGQA | LLM-A | 56.33% | 9.10 | 0.310 | 2.040 | 6 |
| FKGQA | Qwen | 51.18% | 9.10 | 0.280 | 1.051 | 4 |
| Spider4FedSPARQL | LLM-A | 45.21% | 9.75 | 0.390 | 9.717 | 50 |
| Spider4FedSPARQL | Qwen | 40.36% | 9.65 | 0.343 | 7.183 | 39 |

Calls count query admissions, not model requests. Downstream timings exclude planning. The two runs occurred in different sessions. No recovery prediction exceeded 14 admissions. Wall time crossed the 55-second admission limit in 46 cases because of startup, scoring and teardown. A candidate timeout does not imply the question failed.

Projection alternatives were active in 326 evaluations with three gains and 26 losses. The mechanism counts describe co-occurrence. Different candidate choices, accounting and timeouts could also affect a pair.

## Recheck

Run `python reports/audit.py` from the project root. It compares the new first-answer SHA-256 signatures with the existing normalized references, joins the control by ID, and checks F1, call limits, paired changes and Holm-adjusted probabilities.

- [recovery.jsonl.gz](recovery.jsonl.gz) contains one record per question and planner. The signature hashes sorted answer/count pairs. Empty signatures indicate no retained prediction. First hit is one-based, with zero for no exact match. Size and overlap count normalized rows.
- [cells.csv](cells.csv) contains the original aggregate export. Baseline denotes Joint and improved denotes the recovery variant, irrespective of the outcome. Rates are fractions, times are seconds and pp is a percentage-point difference. Cluster intervals use question ID prefixes as approximate families.
- [budgets.csv](budgets.csv) and [mechanisms.csv](mechanisms.csv) give the admission checks and activation counts. The compact release verifies scores without rebuilding the experimental search index.

Source comparison archive SHA-256 `2f85e05a604729582a21ca79a69a5428d027fc44c579bd3f1215ea25712081f5`.
