"""Verify the released answer matches and recompute the complete-pipeline metrics."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def signature(answers):
    payload = json.dumps(sorted(answers.items()), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def verify(dataset):
    data = ROOT / "study" / "data" / dataset
    with gzip.open(data / "references.jsonl.gz", "rt", encoding="utf8") as stream:
        gold = {r["id"]: signature(r["answers"]) for r in map(json.loads, stream)}
    with (ROOT / "results" / dataset / "ablation.csv").open(encoding="utf8") as stream:
        table = {r["configuration"]: r for r in csv.DictReader(stream)}
    arms = {}
    checks = 0
    with ZipFile(ROOT / "results" / (dataset + "_full_results.zip")) as archive:
        for path in archive.namelist():
            if "/results/" not in path or not path.endswith(".json"):
                continue
            row = json.loads(archive.read(path))
            arm = arms.setdefault(row["configuration"], {})
            key = row["id"]
            if key in arm or key not in gold:
                raise ValueError(f"Unexpected question in {path}")
            arm[key] = row
            if "skipped" in row:
                continue
            for k, field in enumerate(("answer_em", "top2_answer_em", "top3_answer_em"), 1):
                exact = gold[key] in row["ranked_answer_signatures"][:k]
                if exact != row[field]:
                    raise ValueError(f"Answer mismatch at rank {k} in {path}")
                checks += 1
    for name, rows in arms.items():
        if rows.keys() != gold.keys():
            raise ValueError(f"Incomplete cohort for {name}")
        if name not in table:
            if name == "without_solver":
                continue
            raise ValueError(f"Missing ablation table row for {name}")
        eligible = [r for r in rows.values() if "skipped" not in r]
        if len(eligible) != int(table[name]["scored"]):
            raise ValueError(f"Denominator mismatch for {name}")
        if not eligible:
            continue
        for field, col in (("answer_em", "EA_answer_EM_pct"), ("f1", "macro_F1_pct"),
                           ("top2_answer_em", "top2_EA_pct"), ("top2_f1", "top2_macro_F1_pct"),
                           ("top3_answer_em", "top3_EA_pct"), ("top3_f1", "top3_macro_F1_pct")):
            value = 100 * sum(r[field] for r in eligible) / len(eligible)
            if not math.isclose(value, float(table[name][col]), abs_tol=1e-8):
                raise ValueError(f"Summary mismatch for {name} {col}")
    print(f"{dataset}: {len(gold)} questions, {checks} rank checks")
    for k, field, f1 in ((1,"answer_em","f1"), (2,"top2_answer_em","top2_f1"), (3,"top3_answer_em","top3_f1")):
        complete = arms["complete"].values()
        correct = sum(r[field] for r in complete)
        mean = sum(r[f1] for r in complete) / len(complete)
        print(f"  @{k}  {correct}/{len(complete)}  exact {correct/len(complete):.2%}  macro F1 {mean:.2%}")


if __name__ == "__main__":
    for benchmark in ("fkgqa", "spider"):
        verify(benchmark)
