# Reproduce the deterministic improvement study

Run from the repository root with Python 3.11 or newer and preferably a fresh environment. All commands below use frozen local assets and saved planner outputs.

~~~sh
python -m pip install -r requirements.txt
python study/verify_improvement_assets.py
python -m unittest discover -s tests -v
python verify_results.py
~~~

Run the asset verifier with `--download-missing` to fetch missing files from the baseline commit. Files already present are checked by SHA-256 and kept in place. The recorded [baseline](../configs/baseline.json) and [improved configuration](../configs/improved_v1.json) document the inputs and limits.

~~~sh
python study/study.py --dataset fkgqa --config improved_without_soft_parent --work work --limit 25 --workers 1
python study/study.py --dataset spider --config improved_without_soft_parent --work work --limit 25 --workers 1
python study/study.py --dataset fkgqa --config improved_without_soft_parent --work work --workers 1
python study/study.py --dataset spider --config improved_without_soft_parent --work work --workers 1
python study/report_improvements.py --work work --out work/report
python study/verify_improvement_results.py --work work --configuration improved_without_soft_parent_audit0
python study/replay_improved_ranking.py --work work --configuration improved_without_soft_parent_audit0 --out work/report/ranking_replay_parent_free.csv
~~~

Omit `--limit` for the complete cohort. Each finished question is saved atomically. Run the same command again to resume. Checkpoints are tied to the code and snapshot hashes. A version change requires a new checkpoint directory. Datasets use one-worker local named-graph execution and a 15-second per-query timeout. The Spider graph store expands to several gigabytes on disk.

Use `--matched-budget` on an improved run to cap the policy at eight total evaluations. Select single features or pass `--config improved_without_scope_aware` to run a leave-one-out comparison. Use the same fixed seed and question limit for any pilot comparisons. Set `--audit-extra 0` to score only the attempted pool in the offline survival analysis. Higher audit budgets execute additional queries for diagnostics and can take considerably longer.

The primary comparison uses `improved_without_soft_parent` so both sides run without loading parent metadata. Its scores appear in `work/report/parent_free_comparison.csv`. Use a fresh work directory when switching from the baseline revision. The separate `improved_v1` experiment can use the optional affinity bonus. Removing that bonus in ranking replay measures its effect within a fixed candidate pool.

Try the production entry point with a saved question or supply a new plan as a JSON object containing `question` and `llm_a`.

~~~sh
python predict.py fkgqa --id concert_singer_q1_v1 --config improved_without_soft_parent
python predict.py fkgqa --plan-file my_plan.json --config improved_without_soft_parent
~~~

The reporter writes paired counts and rates on the intersection with the archived baseline. It retains failed questions in the denominator and marks cohorts that are incomplete.
