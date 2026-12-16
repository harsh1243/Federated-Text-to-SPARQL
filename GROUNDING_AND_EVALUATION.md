# Grounding and evaluation

## Entry points and contract

The inference program is [predict.py](predict.py). It accepts a saved question ID, a JSON plan file with `question` and `llm_a` fields, or a question for live planning. The planner contract in [prompts/llm_a.txt](prompts/llm_a.txt) is two fenced blocks. The first block is a schema-independent SELECT SPARQL skeleton. The second maps slot variables to predicate descriptions, class descriptions, and exact entity mentions. The same interface supports precomputed Qwen plans.

## Inference configurations

| Configuration | Source policy | How to run |
| --- | --- | --- |
| Released deterministic baseline | Endpoints independent | `python predict.py fkgqa --plan-file plan.json --config complete` |
| Latest deterministic experiment | Endpoints independent and no soft parent prior | `python predict.py fkgqa --plan-file plan.json --config improved_without_soft_parent` |
| LLM-assisted experiment | Deterministic proposals and a gated semantic review with independent endpoints | `python assisted/s4_assisted_final.py fkgqa` |

The released baseline remains the default. The optional `improved_v1` study configuration can use a soft parent prior. The same-parent ablation imposes a hard common-parent constraint. The primary parent-free comparisons use independent endpoints.

## Follow the data

1. [Hybrid retrieval](study/engine/hybrid_retrieval.py) combines lexical and MiniLM cosine evidence for schema terms. Exact and BM25 name evidence ground named values. The [endpoint index builder](study/engine/s4_endpoint_index.py) builds the endpoint registry, observed type placements, predicate routes and edges, literal evidence, examples, and identity-conflict table. Index artifacts and registered RDF graphs are required for end-to-end inference.
2. [Joint grounding](study/engine/s4_rule_grounder.py) enumerates class placement and property options, filters incompatible choices using observed applicability, validates named values, and checks shared-variable support and cross-endpoint references. The new path adds [scope-aware grounding](study/engine/logical_scopes.py), joint options, adaptive retrieval and retry, and full-pool reranking. [Improvement settings](study/engine/improvement_config.py) resolve these options.
3. The [compiler](study/engine/compiler.py) builds federated SPARQL. The [study runner](study/study.py) localizes SERVICE IRIs to frozen named graphs for the benchmark and uses a 15-second timeout per query. The deterministic ranker returns up to three eligible candidates. The best deployable output is rank 1.
4. The [optional review](assisted/s4_assisted_final.py) consumes deterministic candidates. On gated cases it can retrieve targeted endpoint-local evidence, propose a structured edit, and re-ground through the solver. It validates any final selection against the candidate pool. Live assist requires a separately configured provider, and this release has no full-cohort result for that implementation.

## Compare results

- The [parent-free study](results/improvement_study/RESULTS.md) compares the released baseline with the new grounder on the same original saved LLM-A plans and frozen data. It covers 800 FKGQA and 1,420 Spider4FedSPARQL questions.
- The [planner comparison](results/planners/comparison.json) holds the new parent-free grounder fixed and compares saved original LLM-A, Qwen-1565 and Qwen-270 plans. The Qwen decoding caps were 512 and 610 new tokens respectively. [Checkpoint provenance](results/planners/qwen_checkpoint_270_tok610_manifest.json) identifies the model and plan archive.
- The [answer scorer](study/engine/s4_answer_metrics.py) compares normalized bags for FKGQA and normalized sets for Spider. Numerically equivalent literals compare equally. Exact @K is answer-match success at any returned rank up to K. Macro F1 @K averages the best F1 among those ranks per question. These are execution metrics, with normalized column and row order. They do not establish structural query equivalence.
- [Ablations and diagnostics](README.md) cover endpoint evidence, entity verification, solver pruning, retrieval and oracle retrieval. [Reproduction commands](docs/REPRODUCE_IMPROVED.md) document how to restore the frozen assets by checksum. See [planner replay](docs/PLANNER_REPLAY.md) for evaluating an exported plan ZIP.
