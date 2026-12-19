# Execution engine

Use the [reproduction guide](../START_HERE.md) for the release commands. The [Joint layer](../joint/policy.py) adds the field and source scoring changes to the engine. The release builds a graph-only neutral index from each graphs.zip and the endpoint registry in index.sqlite. It does not pass a parent mapping to the solver. The two released plan collections are under [plans](../plans/README.md). The [study report](../reports/README.md) is the score reference.
