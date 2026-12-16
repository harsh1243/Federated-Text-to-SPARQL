# Evaluate a planner on the frozen federation

This experiment changes the logical planner while keeping the endpoint snapshots, scorer and `improved_without_soft_parent` grounder fixed. The other [grounding experiment](../results/improvement_study/RESULTS.md) keeps the plans fixed and changes the grounder.

## Recorded execution results

These counts come from the [archived comparison](../results/planners/comparison.json). Exact@1 checks the normalized answer of the first ranked candidate. The average F1 includes unanswered questions as zeros. Top-3 counts questions where at least one of the first three returned answers matches. A correct answer can come from a semantically wrong plan, as the [airport example](../results/improvement_study/reference_audit.md) illustrates.

| Dataset | Planner | Exact@1 | Macro F1@1 | Exact@3 | No answer |
| --- | --- | ---: | ---: | ---: | ---: |
| FKGQA | LLM-A | 389/800 | 55.74% | 448/800 | 80 |
| FKGQA | Qwen 1565 | 305/800 | 43.60% | 363/800 | 151 |
| FKGQA | Qwen 270 | 349/800 | 50.24% | 393/800 | 89 |
| Spider4FedSPARQL | LLM-A | 585/1,420 | 45.84% | 710/1,420 | 191 |
| Spider4FedSPARQL | Qwen 1565 | 435/1,420 | 33.74% | 562/1,420 | 258 |
| Spider4FedSPARQL | Qwen 270 | 435/1,420 | 34.79% | 556/1,420 | 210 |

Checkpoint 270 gained 110 correct FKGQA answers and lost 66 relative to 1565. On Spider the total stayed constant, with 166 gains and 166 losses. The [1565 manifest](../results/planners/qwen_checkpoint_1565_manifest.json) records a 512-token output limit. The [270 manifest](../results/planners/qwen_checkpoint_270_tok610_manifest.json) records 610. This difference limits conclusions about training alone. The two benchmarks informed development. Use independent held-out data to assess generalization.

## Run your own archive

Use Python 3.11+ from the repository root. The original LLM-A plans are bundled. Supply your own Qwen generation archive for the commands below. Its filename can change. The manifest and dataset folders must share a directory inside the ZIP.

- `inference_manifest.json` records model and generation settings.
- `fkgqa/plans.json` and `spider/plans.json` are JSON arrays. Each item contains `id`, `question` and the two-block `llm_a` string. Use the exact released ID and text. Preserve failures as empty strings.

```sh
python study/replay_plans.py plans.zip --check-only
python -m pip install -r requirements.txt
python study/verify_improvement_assets.py
python study/replay_plans.py plans.zip --dataset fkgqa --limit 25
python study/replay_plans.py plans.zip
```

The first command checks the question sets with the Python standard library. It accepts reordered rows and rejects duplicate, changed or missing questions. It does not check whether a plan answers its question. Use `--dataset spider` for a single-dataset archive. Full runs use one worker, seed 20261127, a 15-second query timeout and no parent map. The runner keeps unsupported generations in the denominator. Frozen reference answers are used for scoring only.

The script prints the work directory under `work/planners/<archive SHA-256>`. Keep that folder to resume. Counts cover all saved rows there, including earlier runs of the same archive. Choose a fresh `--work` root after changes to source code. Replace `RUN_DIRECTORY` below with the printed path.

```sh
python study/verify_improvement_results.py --work RUN_DIRECTORY --configuration improved_without_soft_parent_audit0
```

Check that both datasets report full counts before comparing results. The generated per-question files contain predictions, execution diagnostics and answer metrics. Compare the same question IDs across systems. The report script for the grounding experiment uses the published `complete` baseline, so its comparison column answers a different question.

## Round 3 status

Checkpoint 516 continued checkpoint 270 for three epochs with a peak learning rate of 0.00002. Its 5,500 training examples combine 4,500 new examples and 1,000 earlier training examples. The final epoch used a separate 500-question synthetic validation set. The run reported 99.6% syntax validity, 96.8% slot validity and 19.4% strict plan proxy match. The proxy checks normalized structure and entity bindings. Validation sets differed across training rounds. **No execution result for checkpoint 516 is included here.** Use the replay command with its exported ZIP to measure benchmark performance.
