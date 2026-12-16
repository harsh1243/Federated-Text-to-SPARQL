# Parent-free benchmark results

Both systems used the same frozen plans, endpoint snapshots, cohorts, and answer scorer. The baseline is the verified released independent configuration. The new run used `improved_without_soft_parent` with one local worker and a 15-second per-query timeout. Neither configuration used a parent–shard mapping. No planner calls, model fine-tuning, or new persistent indexes were needed.

| Benchmark | Questions | Top-1 exact | Top-2 exact | Top-3 exact |
| --- | ---: | ---: | ---: | ---: |
| FKGQA | 800 | 386 → 389 | 436 → 436 | 442 → 448 |
| Spider4FedSPARQL | 1,420 | 599 → 585 | 712 → 680 | 731 → 710 |

| Benchmark | Macro F1 @1 | Macro F1 @2 | Macro F1 @3 |
| --- | ---: | ---: | ---: |
| FKGQA | 55.31% → 55.74% | 60.89% → 61.73% | 61.87% → 63.43% |
| Spider4FedSPARQL | 47.20% → 45.84% | 55.05% → 52.63% | 56.51% → 54.71% |

The paired Top-1 difference was +0.375 percentage points for FKGQA and −0.986 points for Spider. The approximate 95% paired bootstrap intervals were [−0.88, +1.75] and [−2.11, +0.07] percentage points, respectively. FKGQA had 16 gains and 13 losses. Spider had 26 gains and 40 losses. This comparison supports keeping the published baseline as the default.

The new run averaged 8.61 query executions on FKGQA and 9.15 on Spider, with median inference times of 0.34 s and 0.67 s. The respective 95th percentiles were 2.60 s and 7.85 s. Wall times including initialization, timeout handling, and offline diagnostics were approximately 17.5 min and 83.1 min on the local machine. The mean execution count excludes separate witness probes, whose counts are recorded in the stage diagnostics.

In the fixed-pool replay, the additional ranking features improved Top-1 by 11 FKGQA and 10 Spider questions relative to removing those features from the new scorer. This replay holds the candidate pool fixed. The complete new pipeline still scored lower on Spider. Answer-matching candidates appeared somewhere in the executed pools for 456 FKGQA and 757 Spider questions.

The 25-question pilots capped the new pipeline at eight total executions. FKGQA Top-1 was 13/25 versus 11/25 for the archived baseline on those IDs. Spider Top-1 was 9/25 versus 10/25. The eight-execution result is a pilot. The archived baseline used its original per-pass budget.

See [paired scores](parent_free_comparison.csv), [ranking replay](ranking_replay_parent_free.csv), [failure categories](failure_analysis.md), [reference audit](reference_audit.md), and [test output](test_report.txt). This is a retrospective comparison. The original benchmark references and eligibility rules were preserved.
