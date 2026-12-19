"""Generate ranked SERVICE queries with the published Joint configuration."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "joint"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fkgqa", "spider"])
    parser.add_argument("--planner", choices=["Qwen", "LLMA"], default="Qwen")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--id")
    source.add_argument(
        "--plan-file", type=Path, help="Trusted JSON object with question and llm_a"
    )
    args = parser.parse_args()
    os.environ.update(STUDY_ENCODER_DEVICE="cpu", TOKENIZERS_PARALLELISM="false")
    import worker

    d = args.dataset
    item = (
        json.loads(args.plan_file.read_bytes())
        if args.plan_file
        else worker.plans(d, args.planner).get(args.id)
    )
    if not item or not all(isinstance(item.get(k), str) for k in ("question", "llm_a")):
        parser.error("Unknown ID or invalid plan")
    worker.prepare_local(d)
    index, executor, _ = worker.get(d, False)
    trace = worker.study.hooks.start([])
    try:
        _, _, diag, timing = worker.predict(item, index, executor, "Joint", d, item.get("id"))
        print(
            json.dumps(
                dict(
                    question=item["question"],
                    candidates=diag.get("pool", [])[:3],
                    failure=diag.get("failure"),
                    timing=timing,
                ),
                indent=2,
                default=str,
            )
        )
    finally:
        worker.study.hooks.trace = None
        worker.close()


if __name__ == "__main__":
    main()
