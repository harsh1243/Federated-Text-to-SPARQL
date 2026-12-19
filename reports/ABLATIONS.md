# Matched ablations

[Report](README.md) · [Exact tests and intervals](paired.csv) · [All absolute scores](metrics.csv) · [Figure PDF](figures/ablations.pdf)

Each comparison holds the questions and saved plans fixed and changes one configuration relative to Joint. Each group has 21 eligible comparisons. A positive difference means fewer correct first answers after removal. A negative difference means removal helped. The effects are conditional and cannot be summed.

![Ablation point estimates and 95% intervals by dataset and planner](figures/ablations.svg)

**Figure 3.** Points show Joint minus variant accuracy in percentage points. Horizontal lines show paired 95% bootstrap intervals. Filled markers indicate Holm-adjusted p below 0.05. The bottom panel uses a wider scale because removing cross-endpoint links substantially changes which answers can be reached.

## What changes the outcome?

- **Connectivity.** Removing cross-endpoint links costs 18.88–19.12 points on FKGQA and 39.37–40.77 on Spider. This intervention changes graph reachability. It cannot isolate the quality of the scoring function.
- **Placement and search.** Removing the soft placement score costs 6.75–8.62 points on FKGQA. On Spider the greedy restriction costs 7.18–8.31 points. Its effect on FKGQA stays below one point.
- **Source scoring.** Removing the source module improves FKGQA slightly in both runs but reduces Spider accuracy by more than two points for both planners. The results do not support a universal improvement.
- **Pruning.** Zero net change in exact accuracy can coincide with different attempted queries or different answers. The paired CSV includes both counts.

## Accuracy drop in percentage points

**Bold** cells pass the adjusted significance threshold. N/A denotes an inapplicable comparison. Values are rounded to the nearest hundredth using ties to even.

| Code | FKGQA Qwen | FKGQA LLM-A | Spider Qwen | Spider LLM-A |
|---|---:|---:|---:|---:|
| A1 | -0.75 | -0.12 | **+2.39** | **+2.18** |
| A2 | +0.12 | +0.50 | +0.14 | +0.70 |
| A3 | -0.12 | +0.00 | +0.00 | +0.07 |
| A4 | +0.12 | +0.62 | +0.56 | +0.07 |
| A5 | -0.62 | -1.00 | **+2.18** | **+2.32** |
| A6 | -0.25 | -0.50 | -0.28 | +0.28 |
| C1 | +0.50 | -0.62 | +0.28 | -0.35 |
| C2 | +0.00 | +0.00 | +0.07 | +0.14 |
| C3 | +0.62 | +1.62 | **+3.10** | **+4.58** |
| C4 | -0.50 | +0.00 | -0.07 | +0.28 |
| C5 | -0.25 | +0.00 | +0.21 | -0.14 |
| C6 | +0.00 | +0.00 | -0.14 | +0.35 |
| C7 | -0.50 | +0.12 | +0.70 | -0.70 |
| C8 | N/A | N/A | N/A | N/A |
| C9 | +0.50 | +0.62 | **+8.31** | **+7.18** |
| C10 | **+6.75** | **+8.62** | **+3.94** | **+2.68** |
| C_numeric | +0.00 | -0.12 | +0.00 | +0.00 |
| C_condition | +0.38 | +0.00 | +0.14 | +0.00 |
| C_no_anchor_score | +0.25 | +0.25 | +0.00 | -0.35 |
| C_no_predicate_fit | +0.12 | -0.50 | -0.56 | +0.42 |
| C_arc | +0.00 | +0.00 | +0.00 | +0.00 |
| C_cross_ref | **+18.88** | **+19.12** | **+39.37** | **+40.77** |

## Interventions

| Code | Change from Joint |
|---|---|
| A1 | Remove the source module (shortlist, placement and candidate bonuses). Retain upgraded fields. |
| A2 | Restore the native field chooser, including the fast branch. |
| A3 | Remove extra endpoint proposals from the shortlist. |
| A4 | Remove the extra source signal from table placement. |
| A5 | Remove the compiled endpoint-set quality bonus. |
| A6 | Disable the second pass and cap execution at eight calls. |
| C1 | Remove class and variable fit from table scoring. Retain the source bonus. |
| C2 | Skip early field pruning. Later feasibility checks remain active. |
| C3 | Permit unverified requested literals during grounding. |
| C4 | Remove the direction bonus while preserving actual edge direction. |
| C5 | Relax agreement between repeated property slots. |
| C6 | Replace observed target support with class-level range evidence. |
| C7 | Restrict indexed paths to a single edge. |
| C8 | Remove indexed owl:sameAs edges. Neither dataset has eligible edges. |
| C9 | Use greedy search with beam, assignment and variant counts set to one. |
| C10 | Remove the full optional placement score, including the source term. |
| C_numeric | Remove numeric sample preference. |
| C_condition | Remove filter-value scoring while retaining the filters. |
| C_no_anchor_score | Remove anchor scores from placement. Feasibility remains enforced. |
| C_no_predicate_fit | Suppress predicate catalog scoring during grounding. Keep the dense field signal. |
| C_arc | Disable arc pruning. |
| C_cross_ref | Remove cross-endpoint Ref- links during evidence construction. |

## Statistical protocol

For each paired question, count a loss when Joint alone is correct and a gain when only the variant is correct. Drop equals 100 × (losses − gains) / cohort size. The two-sided exact McNemar test conditions on the discordant pairs. Holm adjustment is separate for each benchmark–planner family of 21 comparisons. No claim of multiplicity control across the four families is made.

The interval calculation resamples the loss, gain and tie counts with a multinomial bootstrap of 4,000 replicates (seed 20261127). The 2.5th and 97.5th percentiles are unadjusted. Related question templates may be correlated. These are exploratory, question-level comparisons. Timeout-free sensitivity estimates exclude pairs with timeouts on either side. The main estimates retain all questions.
