"""Build the report from the published control and paired observations."""

from pathlib import Path
import csv, gzip
from decimal import Decimal

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def number(x):
    return f"{Decimal(x):.2f}"


def name(d, p):
    return (
        ("FKGQA" if d == "fkgqa" else "Spider4FedSPARQL")
        + " | "
        + ("Qwen 4B" if p == "Qwen" else "LLM-A V2")
    )


keys = [(d, p) for d in ["fkgqa", "spider"] for p in ["Qwen", "LLMA"]]
metrics = {
    (r["dataset"], r["planner"], r["split"]): r for r in read("metrics") if r["arm"] == "Joint"
}
times = {
    (r["dataset"], r["planner"], r["stage"]): r for r in read("timing_ms") if r["arm"] == "Joint"
}
doc = """# Evaluation report

[Repository](../README.md) · [All removals](ABLATIONS.md) · [Metrics CSV](metrics.csv) · [Timings CSV](timing_ms.csv) · [Paired tests](paired.csv)

[Recovery under a fixed query budget](transfer/README.md) · [QALD-4 Biomedical comparison](qald4/README.md)

This report covers the default Joint solver. The two linked experiments evaluate recovery under different candidate budgets. Their observations are separate from the ablation totals below.

## Answer quality

Scores are percentages. Exact@k counts a hit through rank k. Macro F1 uses the first retained answer only. The pool column gives the fraction with an exact match anywhere in the executed, retained pool. It is an oracle bound for reordering those candidates alone. Endpoint EM compares the first candidate's endpoint set with the annotated set.

| Benchmark | Planner | Hits | Exact@1 | Exact@2 | Exact@3 | Macro F1 | Pool | Endpoint EM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""
for d, p in keys:
    r = metrics[d, p, "all"]
    doc += (
        f"| {name(d,p)} | {r['hits']}/{r['n']} | "
        + " | ".join(
            number(r[k])
            for k in ["top1", "top2", "top3", "macro_f1", "pool_ceiling", "endpoint_exact"]
        )
        + " |\n"
    )
doc += """
![Answer accuracy and macro F1](figures/performance.svg)

[Figure 1 · PDF](figures/performance.pdf). On Spider, the two planners differ by 23 exact first answers. Across their full retained pools the difference narrows to 13 questions.

## Where correct answers are lost

The last four columns partition the cohort. A later hit indicates a ranking opportunity. A nonempty miss can arise from a faulty plan, grounding, search limits or execution. These outcome counts do not identify a unique cause.

| Benchmark | Planner | Correct first | Correct later | Nonempty miss | Empty pool |
|---|---|---:|---:|---:|---:|
"""
for d, p in keys:
    with gzip.open(ROOT / "records" / f"{d}_{p}_Joint.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    counts = [
        sum(int(r["first_hit"]) == 1 for r in rows),
        sum(int(r["first_hit"]) > 1 for r in rows),
        sum(int(r["pool"]) > 0 and int(r["first_hit"]) == 0 for r in rows),
        sum(int(r["pool"]) == 0 for r in rows),
    ]
    assert sum(counts) == len(rows)
    doc += f"| {name(d,p)} | " + " | ".join(map(str, counts)) + " |\n"
doc += """
## Questions requiring multiple endpoints

The subset requires at least two distinct endpoints in the reference. The 800 FKGQA questions include 192 single-endpoint cases. All 1,420 eligible Spider questions satisfy the multi-endpoint criterion. The [cohort manifest](../study/data/spider/cohort.json) lists the 21 excluded IDs from the original 1,441.

| Benchmark | Planner | Hits | Exact@1 | Macro F1 |
|---|---|---:|---:|---:|
"""
for d, p in keys:
    r = metrics[d, p, "multi_endpoint"]
    doc += (
        f"| {name(d,p)} | {r['hits']}/{r['n']} | {number(r['top1'])} | {number(r['macro_f1'])} |\n"
    )
doc += """
## Query time under parallel load

Each duration is elapsed time inside one prediction in milliseconds, with 32 persistent CPU workers sharing the machine. Heavy-tailed execution makes the median and the upper percentiles informative. Do not divide these durations by 32. T1 generation, index construction, queueing, scoring and remote endpoint latency are excluded.

| Benchmark | Planner | Mean | Median | P95 | P99 | Mean calls | Timeouts | Questions with timeout | Query errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for d, p in keys:
    r = metrics[d, p, "all"]
    t = times[d, p, "seconds"]
    doc += (
        f"| {name(d,p)} | "
        + " | ".join(number(t[k]) for k in ["mean_ms", "median_ms", "p95_ms", "p99_ms"])
        + f" | {number(r['mean_calls'])} | {r['timeouts']} | {r['affected']} | {r['errors']} |\n"
    )
doc += """
Calls include execution and witness probes. Timeouts and errors are attempt counts. A question can incur several failures and still return a correct answer. All eligible questions remain in the denominator.

### Mean time by stage (ms)

| Benchmark | Planner | T2 retrieval | T3 grounding | T4 compilation | T5 execution | T6 ranking | Other |
|---|---|---:|---:|---:|---:|---:|---:|
"""
for d, p in keys:
    doc += (
        f"| {name(d,p)} | "
        + " | ".join(
            number(times[d, p, s]["mean_ms"]) for s in ["T2", "T3", "T4", "T5", "T6", "other"]
        )
        + " |\n"
    )
doc += """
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
"""
(ROOT / "README.md").write_text(doc, encoding="utf8")

descriptions = {
    "A1": "Remove the source module (shortlist, placement and candidate bonuses). Retain upgraded fields.",
    "A2": "Restore the native field chooser, including the fast branch.",
    "A3": "Remove extra endpoint proposals from the shortlist.",
    "A4": "Remove the extra source signal from table placement.",
    "A5": "Remove the compiled endpoint-set quality bonus.",
    "A6": "Disable the second pass and cap execution at eight calls.",
    "C1": "Remove class and variable fit from table scoring. Retain the source bonus.",
    "C2": "Skip early field pruning. Later feasibility checks remain active.",
    "C3": "Permit unverified requested literals during grounding.",
    "C4": "Remove the direction bonus while preserving actual edge direction.",
    "C5": "Relax agreement between repeated property slots.",
    "C6": "Replace observed target support with class-level range evidence.",
    "C7": "Restrict indexed paths to a single edge.",
    "C8": "Remove indexed owl:sameAs edges. Neither dataset has eligible edges.",
    "C9": "Use greedy search with beam, assignment and variant counts set to one.",
    "C10": "Remove the full optional placement score, including the source term.",
    "C_numeric": "Remove numeric sample preference.",
    "C_condition": "Remove filter-value scoring while retaining the filters.",
    "C_no_anchor_score": "Remove anchor scores from placement. Feasibility remains enforced.",
    "C_no_predicate_fit": "Suppress predicate catalog scoring during grounding. Keep the dense field signal.",
    "C_arc": "Disable arc pruning.",
    "C_cross_ref": "Remove cross-endpoint Ref- links during evidence construction.",
}
tests = read("paired")
arms = {r["arm"] for r in tests}
doc = """# Matched ablations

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
"""
for code in descriptions:
    arm = next((a for a in arms if a == code or a.startswith(code + "_")), None)
    values = []
    for d, p in keys:
        if arm is None:
            assert code == "C8"
            values.append("N/A")
            continue
        r = next(t for t in tests if t["dataset"] == d and t["planner"] == p and t["arm"] == arm)
        val = f"{Decimal(r['drop_pp']):+.2f}"
        values.append(f"**{val}**" if float(r["holm_p"]) < 0.05 else val)
    doc += "| " + code + " | " + " | ".join(values) + " |\n"
doc += """
## Interventions

| Code | Change from Joint |
|---|---|
"""
for code, desc in descriptions.items():
    doc += f"| {code} | {desc} |\n"
doc += """
## Statistical protocol

For each paired question, count a loss when Joint alone is correct and a gain when only the variant is correct. Drop equals 100 × (losses − gains) / cohort size. The two-sided exact McNemar test conditions on the discordant pairs. Holm adjustment is separate for each benchmark–planner family of 21 comparisons. No claim of multiplicity control across the four families is made.

The interval calculation resamples the loss, gain and tie counts with a multinomial bootstrap of 4,000 replicates (seed 20261127). The 2.5th and 97.5th percentiles are unadjusted. Related question templates may be correlated. These are exploratory, question-level comparisons. Timeout-free sensitivity estimates exclude pairs with timeouts on either side. The main estimates retain all questions.
"""
(ROOT / "ABLATIONS.md").write_text(doc, encoding="utf8")
