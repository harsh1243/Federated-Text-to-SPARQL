# Reproduce the evaluation

## 1. Audit the published observations

Use a normal Git checkout with the included binary assets. Run commands at repository root. This path uses Python 3.11+ and its standard library.

```sh
python verify_results.py
```

Expected totals, in order, are 368, 399, 576 and 599 exact first answers. Verification reads 97,680 prediction records and checks 84 paired contrasts. It does not execute RDF queries. The hashes refer to repository bytes. Use a clean checkout with unchanged line endings.

## 2. Rebuild a prediction

The reference environment used 32 CPU workers, local RDF stores and CPU encoding. Linux and Python 3.12 are recommended. Use a virtual environment with a CPU build of PyTorch. No paid API, GPU or external endpoint server is required. Leave several GB of disk space for graph stores, indexes and vectors, plus additional space for checkpoints in a full study.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python predict.py fkgqa --planner LLMA --id battle_death_q254_v1
```

Use `--planner Qwen` for the fine-tuned planner. To supply a new plan, pass `--plan-file input.json` instead of `--id`. The file must contain a trusted JSON object with question and llm_a strings in the [saved format](plans/README.md). This command prints the ordered queries, answer signatures and per-prediction timings. The logical SERVICE URLs identify local snapshots. They are not public network services.

## 3. Re-execute the study

```sh
python joint/replay.py --smoke --ablations --workers 2
python joint/replay.py --workers 4
python joint/replay.py --ablations --workers 4
```

The first command runs 176 evaluations, one question per partition for both planners, datasets and all 22 eligible configurations. It still prepares both local graph stores. The second runs the 4,440 controls. The third reuses completed controls and adds 93,240 ablation evaluations. To match the original concurrency use 32 workers on a suitably provisioned host. Start with one or two workers on a laptop. Each worker uses its own encoder, index connections and supervised execution process. Do not run simultaneous preparations on the same work directory.

Reissue the same command after interruption. Completed jobs are committed individually to progress.sqlite in the printed run folder. Smoke tests have a separate folder. The control and ablations reports live below the run folder. Published records in reports/ stay unchanged. If the local data, model or engine changes, use a fresh work directory. The timing tables of a resumed run describe individual predictions, not the elapsed time between sessions.

The fixed configuration is defined by [assets.py](joint/assets.py), [policy.py](joint/policy.py) and the [search budgets](study/engine/improvement_config.py). The worker scores after prediction. The report uses paired exact tests and a seeded bootstrap. Do not use the underlying engine's standalone development modes for the reported numbers.

## 4. Regenerate graphics and tables

```sh
python -m pip install matplotlib
python reports/figures.py
python reports/tables.py
```

The scripts use the published CSV files. See the [report](reports/README.md) and [ablation protocol](reports/ABLATIONS.md) for definitions. Different numerical libraries, execution timeouts and thread schedules can shift measurements. Record runtime versions and worker count with any new results.

## 5. Review the additional studies

Run these commands from the repository root using Python 3.11 or newer. No network requests or model inference are involved.

```sh
python reports/audit.py
```

The [audit](reports/audit.py) verifies the additional file checksums, matches each recovery signature to the same reference used by the control, checks Holm-adjusted statistics, replays biomedical selection from the saved candidate pool and scores the RDF bindings. It also recalculates cost and timing summaries. Expect 396, 359, 584 and 524 exact recovery answers in dataset order (LLM-A then Qwen), followed by 24 strict hits in the QALD-4 repeat and three for each external system.

To rebuild the four derived biomedical CSV tables and both additional figures, use a working copy. Matplotlib is needed only for figures.

```sh
python reports/audit.py --write
python reports/study_figures.py
```

The [transfer study](reports/transfer/README.md) provides compact records and the [biomedical study](reports/qald4/README.md) provides queries, answers, selection inputs and a de-identified usage ledger. These support offline verification. Full regeneration of the exploratory runs requires additional graph indexes, candidate generators and agent environments. The earlier prediction commands target the default Joint pipeline only.

The root SHA256SUMS covers the original evaluation assets. The separate [study manifest](reports/STUDY_SHA256SUMS) covers the new audit inputs and tables. Check regenerated outputs against a clean checkout before replacing published records.
