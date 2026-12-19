"""Evaluate a saved planner ZIP with the fixed independent-endpoint grounder."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
CONFIG = "improved_without_soft_parent"
DATASETS = ("fkgqa", "spider")


def read_plans(archive, dataset, frozen):
    """Accept a renamed ZIP. Read known members without extracting external paths."""
    with ZipFile(archive) as z:
        manifests = [p for p in z.namelist() if p.split("/")[-1] == "inference_manifest.json"]
        if len(manifests) != 1:
            raise ValueError("Expected a single inference_manifest.json")
        prefix = manifests[0][:-len("inference_manifest.json")]
        key = prefix + dataset + "/plans.json"
        if z.namelist().count(key) != 1:
            raise ValueError(f"Expected one {dataset}/plans.json next to the manifest")
        manifest = json.loads(z.read(manifests[0]))
        rows = json.loads(z.read(key))
    expected = {r["id"]: r["question"] for r in frozen}
    if not isinstance(rows, list) or len(rows) != len(expected) or len(expected) != len(frozen):
        raise ValueError("Question count differs from the released cohort")
    clean = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("llm_a"), str):
            raise ValueError("Every question requires a string llm_a, including failed generations")
        qid = row.get("id")
        if qid not in expected or row.get("question") != expected.pop(qid):
            raise ValueError(f"Unknown, duplicate or changed question {qid!r}")
        clean.append({k: row[k] for k in ("id", "question", "llm_a")})
    return manifest, clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    parser.add_argument("--work", type=Path, default=Path("work/planners"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    opts = parser.parse_args()
    if opts.limit < 0:
        parser.error("--limit must be nonnegative")
    sha = hashlib.sha256(opts.archive.read_bytes()).hexdigest()
    work = opts.work / sha
    inputs = {}
    for dataset in opts.dataset or DATASETS:
        data = ROOT / "data" / dataset
        frozen = json.loads(gzip.decompress((ROOT.parent / "plans" / f"{dataset}_LLMA.json.gz").read_bytes()))
        manifest, plans = read_plans(opts.archive, dataset, frozen)
        inputs[dataset] = (data, plans)
        print(f"{dataset} | {len(plans)} IDs and questions aligned")
    print(f"Archive SHA-256 {sha}")
    if opts.check_only:
        return
    import study
    work.mkdir(parents=True, exist_ok=True)
    print(f"Results directory {work}", flush=True)
    provenance = dict(archive_sha256=sha, configuration=CONFIG, inference=manifest)
    (work / "replay.json").write_text(json.dumps(provenance, indent=2), encoding="utf8")
    for dataset, (data, plans) in inputs.items():
        path = work / (dataset + "_plans.json")
        path.write_text(json.dumps(plans, sort_keys=True), encoding="utf8")
        study.run(dataset, CONFIG, data, work / dataset, limit=opts.limit, seed=20261127,
                  audit=0, workers="1", plans_path=path)
        directory = work / dataset / "results" / (CONFIG + "_audit0")
        saved = [json.loads(f.read_bytes()) for f in directory.glob("*.json")]
        if not saved:
            raise RuntimeError("No results saved")
        correct = sum(r["answer_em"] for r in saved)
        mean = sum(r["f1"] for r in saved) / len(saved)
        print(f"{dataset} | saved {len(saved)}/{len(plans)} | exact@1 {correct}/{len(saved)} "
              f"| macro F1@1 {mean:.2%} | no answer {sum(not r['returned'] for r in saved)}")


if __name__ == "__main__":
    main()
