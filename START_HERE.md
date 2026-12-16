# Start here

| Goal | Entry point |
| --- | --- |
| Check the archived baseline scores without a model or GPU | Run `python verify_results.py` from the repository root |
| Trace a question through the system | [Grounding and evaluation](GROUNDING_AND_EVALUATION.md) |
| Run the deterministic experiments | [Setup and commands](docs/REPRODUCE_IMPROVED.md) |
| Compare saved planner outputs | [Qwen and LLM-A replay](docs/PLANNER_REPLAY.md) |
| Understand the ranking and search changes | [Feature switches and limitations](docs/PIPELINE_IMPROVEMENTS.md) |
| Inspect paired results, failures and timing | [Grounder study](results/improvement_study/RESULTS.md) |

## Which configuration should I use?

Start with `complete` to reproduce the released pipeline. Use `improved_without_soft_parent` to compare planners under a fixed grounder that treats endpoints independently. The optional `improved_v1` uses a soft preference for endpoints from the same parent. This preference differs from the hard same-parent constraint in the original ablations.

## Run the local tests

From a fresh Python 3.11+ environment at the repository root, run the following commands. The fixtures use local RDF data and require no API key.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python assisted/test_assisted_final.py -v
```

Use a new work directory when upgrading from the original release. Keep previous results for comparison. The generated graph stores require several GB of disk space. The [optional assisted reviewer](assisted/s4_assisted_final.py) can send data to an external model provider. Select it explicitly only when you intend to run that experiment.
