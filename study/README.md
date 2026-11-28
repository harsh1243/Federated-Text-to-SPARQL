# Deterministic federated SPARQL study

Upload `deterministic_hybrid_kaggle.zip` as a Kaggle dataset. Import `deterministic_study.ipynb` as a notebook, attach that dataset, and run the cells. The notebook recognizes either the extracted dataset or the original ZIP. It uses Kaggle's Python environment with pandas, NumPy, PyTorch, Transformers, and the bundled Linux x86-64 PyOxigraph wheel. The encoder weights and tokenizer are included. Inference starts from the saved natural-language plans and requires no API key.

## Running the experiments

The first table reads the verified full-cohort local results immediately. An optional cell reruns just the new reranker on archived candidate pools. The remaining cells rebuild the endpoint graphs and run fresh end-to-end experiments. The default pilot uses the same 25 questions per dataset per configuration. Set `LIMIT=0` for the full 800 FKGQA and 1,420 eligible Spider4FedSPARQL questions. The additional 21 Spider plans are listed separately. Set `AUDIT_EXTRA=-1` to execute every compiled alternative in the retrospective survival audit. That setting can take substantially longer.

The study writes per-question checkpoints, graphs and CSV tables in `/kaggle/working/hybrid_study_parallel_outputs`. Save this output to keep it between Kaggle sessions. A full Spider graph import can require several GB of writable disk. The GPU accelerates MiniLM scoring. The constraint solver and PyOxigraph query execution run on CPU. Set `FORCE_CPU=True` to compare against the archived CPU run. Floating-point differences near a tie and the 15-second query timeout can affect fresh measurements.

## Parallel question evaluation

The notebook defaults to `QUESTION_WORKERS="auto"`. For each experiment it bounds the worker count by pending questions, the allocated CPU quota, estimated available host RAM, and estimated free CUDA memory. Each worker evaluates one question at a time and immediately claims another from a shared queue of pending questions. On multi-GPU sessions, workers are distributed across visible devices. Each worker has its own encoder, endpoint index and query subprocess. The graph store is prepared once per dataset and opened read-only by query workers. Host and device memory allowances are estimates; set a lower integer maximum if needed. The launch log reports the actual count. The CLI accepts the same option as `--workers auto`.

The package retains separate per-question checkpoints for each dataset and configuration. Rerunning an interrupted configuration skips its completed questions. The timing log includes the complete parallel pass; per-question times measure latency. Record the worker count and timeout rate when comparing hardware or reporting results, since contention can affect the 15-second execution cutoff.

## Configurations and measurements

- **Complete** uses independent endpoints, lexical and dense schema/source evidence, exact and BM25 name lookup, the constraint solver, execution, and the new reranker. The reranker reorders the returned three using schema-role fit and corroborated entity names. The two same-parent variants add a constraint on the endpoints in a single compiled query. Only those variants load the parent map.
- **Ablations** switch off the early class applicability test, witnessed instance-link support, both together, entity verification, arc consistency, final nonempty-result rejection, or cross-endpoint reference links. Explicit sameAs removal is marked inapplicable on these two datasets. Separate configurations use the earlier lexical model or the original ranking with hybrid retrieval.
- **Retrieval and efficiency** report question-level component recall, source precision and recall, complete component coverage, stage counts, execution-answer survival and gold-class placement feasibility. The notebook describes the measurement denominators. Unknown survival is recorded when the audit cannot establish it. The oracle receives annotated components and sources as a separate diagnostic. Normal prediction uses the question, plan and index.
- **Accuracy** uses FKGQA result bags and Spider result sets. Typed numeric values compare canonically. At rank K, exact accuracy counts an exact answer anywhere in the first K returned candidates and macro F1 averages the best answer F1 per question. An empty pool contributes zero. Strict query-text EM is available for Spider, which supplies federated reference queries.

## Files

`data/` contains the two frozen indexes, endpoint Turtle archives, saved plans, reference answers, component annotations, provenance and optional parent mappings. `encoder/` contains the bundled all-MiniLM-L6-v2 checkpoint. `benchmark_results/` contains full-cohort summaries and compressed per-question predictions, candidate scores and reranker orders. Reference answers and archived scores are used only in evaluation or the explicitly selected oracle. `checksums.json` records SHA-256 digests for the payload files.
