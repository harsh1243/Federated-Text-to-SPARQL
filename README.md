# Federated Text-to-SPARQL

Turn a natural-language question into a ranked list of federated SPARQL queries. A language model proposes a logical plan. A deterministic solver binds its variables to RDF endpoints, checks joins, compiles `SERVICE` clauses and ranks the executed candidates.

[Start here](START_HERE.md) · [Architecture](GROUNDING_AND_EVALUATION.md) · [Run experiments](docs/REPRODUCE_IMPROVED.md) · [Evaluate a planner ZIP](docs/PLANNER_REPLAY.md)

The repository includes the frozen plans, endpoint snapshots, indexes and baseline results for **800 FKGQA** and **1,420 Spider4FedSPARQL** questions. Saved-plan evaluation runs locally without an API key.

## Which experiment does each number describe?

| Planner | Grounder | FKGQA exact@1 | Spider4FedSPARQL exact@1 |
| --- | --- | ---: | ---: |
| LLM-A | `complete` (default) | 386/800 | 599/1,420 |
| LLM-A | `improved_without_soft_parent` | 389/800 | 585/1,420 |
| Qwen checkpoint 1565 | `improved_without_soft_parent` | 305/800 | 435/1,420 |
| Qwen checkpoint 270 | `improved_without_soft_parent` | 349/800 | 435/1,420 |

The [grounder study](results/improvement_study/RESULTS.md) changes the solver while holding the original plans fixed. It gained three correct answers on FKGQA and lost 14 on Spider, so `complete` remains the default. The [planner study](docs/PLANNER_REPLAY.md) compares the last three rows under one grounder. Exact@1 measures the first returned answer against the benchmark reference. The original LLM-A is a comparison system.

## Verify the published baseline

With Python 3.11 or newer, the following command checks the published results using only the standard library. It compares candidate answer signatures with the reference answers, checks cohort membership, and recomputes the ablation tables from the saved per-question scores.

```sh
python verify_results.py
```

| Independent-endpoint pipeline | Exact @1 | Macro F1 @1 | Exact @2 | Macro F1 @2 | Exact @3 | Macro F1 @3 |
|---|---:|---:|---:|---:|---:|---:|
| FKGQA | 386/800 · 48.25% | 55.31% | 436/800 · 54.50% | 60.89% | 442/800 · 55.25% | 61.87% |
| Spider4FedSPARQL | 599/1,420 · 42.18% | 47.20% | 712/1,420 · 50.14% | 55.05% | 731/1,420 · 51.48% | 56.51% |

These results start from frozen LLM-generated plans. All subsequent steps in the reported pipeline run locally and deterministically subject to the execution timeout and numerical differences between platforms. The optional LLM-assisted reviewer has a separate implementation. Its full-cohort accuracy is pending.

## How the system constructs a query

1. **Plan.** The question-only prompt requests a SPARQL skeleton with variables for schema terms and descriptions for class, predicate and entity slots. [Planning prompt](prompts/llm_a.txt)
2. **Retrieve.** The system combines lexical and MiniLM cosine evidence for classes, predicates and sources. Named values use exact matching and BM25 over observed values. Endpoint names can appear in retrieval evidence. The independent configuration selects endpoints without a parent-KG map. [Hybrid retrieval](study/engine/hybrid_retrieval.py)
3. **Solve jointly.** The solver assigns roles to observed class placements, checks applicable fields, verifies named values, and connects shared variables through witnessed RDF paths. Arc consistency prunes incompatible role pairs before bounded beam search constructs complete assignments. In the parent-aware experiment an additional compilation constraint requires every selected endpoint to share a parent. [Solver](study/engine/s4_rule_grounder.py) · [Endpoint evidence](study/engine/s4_endpoint_grounder.py) · [Parent-aware variant](study/engine/s4_same_parent.py)
4. **Compile, execute and rank the baseline.** The compiler emits federated SPARQL. The evaluator maps endpoint URLs to local named graphs for reproducible execution. Each retrieval pass tries up to eight queries, retains up to five nonempty answers, and returns up to three ranked candidates. An empty pool can trigger an expanded retrieval pass. The final reranker scores schema-role fit and corroborated entity names. Each candidate has a 15-second execution limit. [Compiler](study/engine/compiler.py) · [Reranker](study/engine/hybrid_rerank.py)

## Run a prediction or benchmark

Install the dependencies in a Python 3.11+ virtual environment. A CPU is sufficient. The included notebooks can use a GPU for the encoder. Allow several GB of writable disk for the Spider named-graph store. The frozen study includes the encoder weights, so retrieval works offline.

```sh
python -m pip install -r requirements.txt
python predict.py fkgqa --id battle_death_q254_v1
python study/study.py --dataset fkgqa --config complete --work work --workers 1 --limit 10
```

The prediction command prints the logical plan, ranked federated queries, endpoints and execution counts. To generate a plan for a fresh question, configure an Anthropic-compatible Messages endpoint using `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY`, then use `python predict.py fkgqa --question "How many singers are there?" --model YOUR_MODEL_ID`. This mode sends the question to the configured provider. Saved-plan predictions and the deterministic study require no key.

For the complete cohorts, run

```sh
python study/study.py --dataset fkgqa --config complete --work work --workers 1
python study/study.py --dataset spider --config complete --work work --workers 1
```

The study resumes from per-question files under `work/<dataset>/results/`. Use `--workers auto` for hardware-aware parallel execution. The [study notebook](study/deterministic_study.ipynb) runs the ablations and generates summary tables. Its default is a pilot; set `LIMIT=0` for a full run. On Kaggle attach the contents of [study](study/) as an input dataset. The [executed Spider notebook](notebooks/spider_full_executed.ipynb) includes the separate single-query baseline and its code.

## Ablations and diagnostics

| Top-1 execution answer accuracy | FKGQA | Spider4FedSPARQL |
|---|---:|---:|
| Full hybrid, independent endpoints | 48.25% | 42.18% |
| Earlier lexical configuration | 49.50% | 38.45% |
| Hybrid with same-parent constraint | 48.13% | 46.55% |
| Without entity verification | 47.38% | 39.72% |
| Without cross-endpoint reference edges | 28.75% | 0.99% |
| Independent top-1 slot choices, one execution | 15.13% | 2.04% |

Enabling the observed cross-endpoint reference edges changes 161 questions from incorrect to correct and five from correct to incorrect on FKGQA. On Spider the corresponding counts are 585 and zero. The single-query comparison also removes joint beam search and execution-guided candidate selection. Its gap measures their combined effect. FKGQA supplies a summary CSV for this comparison; Spider also supplies the individual records. Both snapshots lack indexed `owl:sameAs` edges, so that ablation is marked inapplicable.

The oracle uses reference components and sources. On its eligible subset of 792 FKGQA questions, top-1 accuracy moves from 48.48% to 52.53%. On 1,420 Spider questions it moves from 42.18% to 59.08%. The retrieval tables are first-pass diagnostics. Their top-K component lists do not bound the solver's final accuracy. The pruning tables distinguish role-domain products, beam assignments, templates and queries; the raw domain product counts possible assignments without enumerating them. Early survival marked unknown is inconclusive. [FKGQA tables](results/fkgqa/) · [Spider tables](results/spider/)

## Evaluation protocol and scope

- **Exact answer and F1.** FKGQA compares bags of rows; Spider compares sets of rows. Typed numeric values are canonicalized, so integer 417 and decimal 417.000 compare equally. Values within each row are sorted before hashing, and result-row ordering is ignored. Swapped output columns or a wrong final ordering may therefore receive full answer credit. Strict query-text match is a separate Spider metric. [Scoring implementation](study/engine/s4_answer_metrics.py)
- **Ranks.** Top-1 scores the query chosen for deployment. Exact @K credits a question if any of its first K returned queries matches. Macro F1 @K averages the best row-overlap F1 within K per question. Empty pools contribute zero. The main table includes all eligible questions, including ones on which a candidate timed out.
- **Cohorts.** The artifacts contain 800 FKGQA questions and 1,420 eligible Spider questions from 1,441 saved Spider plans. The 21 excluded IDs are recorded in the [Spider cohort](study/data/spider/cohort.json). The two evaluated cohorts share 241 question texts after case, punctuation and whitespace normalization. Accuracy on the nonoverlapping questions is 270/559 for FKGQA and 502/1,179 for Spider. These are related sharded benchmarks; transfer to unrelated federations remains an open evaluation.
- **Saved plans.** The generation manifests record 798 Sonnet and two GPT fallback plans for FKGQA, and 1,440 Sonnet and one GPT fallback across the original 1,441 Spider plans. The [saved plans and reference provenance](study/data/) specify the evaluated inputs.

## Optional LLM-assisted pipeline

The reviewer starts from the same saved plans and frozen independent-endpoint ranking. When the review gate fires, it may request up to two rounds of indexed lookup and propose a structured edit. The solver re-grounds the result and checks the candidate. A separate selection call can choose between materially different executable alternatives by citing a question phrase and a distinguishing query clause. Each response is checkpointed before the next stage. Reference answers enter scoring after the rankings are fixed.

```sh
python assisted/test_assisted_final.py -v
python assisted/s4_assisted_final.py fkgqa --model YOUR_MODEL_ID --limit 10
```

Use the same gateway environment variables as for fresh plan generation. Use `spider` for the second dataset. Add `--pause` to request a stop or `--resume` to continue the same configuration. The runner reports the frozen deterministic baseline, review with deterministic selection, and review with LLM selection on identical IDs. [Assisted runner](assisted/s4_assisted_final.py)

## Artifact contents and attribution

- [Frozen study](study/) contains the engine, indexes, encoder, graphs, plans, compressed candidate pools, checksums and Kaggle study notebook.
- [Results](results/) contains the original Kaggle archives, per-benchmark CSV tables and the FKGQA single-query summary. Candidate signatures support exact-answer verification. The verifier aggregates the recorded F1 values; independent recomputation of row overlap requires query execution.
- The evaluation uses the upstream [FKGQA benchmark](https://github.com/semantisch/fkgqa) and [Spider4FedSPARQL release](https://zenodo.org/records/21454379). Both derive from Spider4SPARQL. The dense encoder is [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2); its [model card](study/encoder/README.md) is included. Upstream benchmarks, weights and bundled dependencies retain their respective terms.
