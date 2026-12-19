"""Audit the release with only the Python standard library. No graph execution."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports"
RAW = REPORT / "records"


def require(ok, *context):
    if not ok:
        raise ValueError(context)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def keyed(records, key):
    result = {x[key]: x for x in records}
    require(len(result) == len(records), "duplicate", key)
    return result


def pct(x, q):
    i = (len(x) - 1) * q
    a = int(i)
    return x[a] + (x[math.ceil(i)] - x[a]) * (i - a)


def digest(counts):
    raw = json.dumps(sorted(counts.items()), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def verify():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        with (ROOT / path).open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == expected, path)
    complete = rows(REPORT / "completeness.csv")
    metrics = rows(REPORT / "metrics.csv")
    tests = rows(REPORT / "paired.csv")
    timing = rows(REPORT / "timing_ms.csv")
    total = 0
    for d, n in [("fkgqa", 800), ("spider", 1420)]:
        with gzip.open(ROOT / "study" / "data" / d / "references.jsonl.gz") as f:
            refs = keyed(list(map(json.loads, f)), "id")
        require(len(refs) == n, d)
        questions = None
        for p in ["Qwen", "LLMA"]:
            tag = f"{d}_{p}"
            with gzip.open(ROOT / "plans" / (tag + ".json.gz")) as f:
                plans = keyed(json.load(f), "id")
            current = {k: v["question"] for k, v in plans.items()}
            require(current.keys() == refs.keys() and questions in (None, current), tag)
            questions = current

            def cell(table):
                return [x for x in table if x["dataset"] == d and x["planner"] == p]

            table = keyed([x for x in cell(metrics) if x["split"] == "all"], "arm")
            comparisons = keyed(cell(tests), "arm")
            require(len(table) == 22 and set(comparisons) == set(table) - {"Joint"}, tag)
            require(
                len(cell(complete)) == 23
                and all(
                    int(r["saved"])
                    == int(r["expected"])
                    == (0 if r["arm"] == "C8_no_sameAs" else n)
                    for r in cell(complete)
                ),
                tag,
            )

            def records(arm):
                result = keyed(rows(RAW / f"{tag}_{arm}.csv.gz"), "id")
                require(result.keys() == refs.keys(), tag, arm)
                return result

            control = records("Joint")
            signatures = records("signatures")
            for k, r in control.items():
                b = signatures[k]
                g = refs[k]["answers"]
                first = next((i for i in (1, 2, 3) if b["rank" + str(i)] == digest(g)), 0)
                hit = int(r["first_hit"])
                require(first == (hit if hit <= 3 else 0), k, tag)
                f1 = 2 * int(b["overlap"]) / (int(b["predicted"]) + sum(g.values()))
                require(abs(float(r["f1"]) - f1) < 1e-8, k, tag)
            for arm, m in table.items():
                data = records(arm)
                total += len(data)
                ranks = [int(r["first_hit"]) for r in data.values()]
                require(int(m["hits"]) == ranks.count(1) and int(m["n"]) == n, tag, arm)
                for rank in (1, 2, 3):
                    value = 100 * sum(0 < h <= rank for h in ranks) / n
                    require(abs(value - float(m["top" + str(rank)])) < 1e-7, tag, arm, rank)
                for col, key, scale in [
                    ("macro_f1", "f1", 100),
                    ("endpoint_exact", "endpoint_exact", 100),
                    ("mean_s", "seconds", 1),
                ]:
                    require(
                        abs(scale * mean(float(r[key]) for r in data.values()) - float(m[col]))
                        < 1e-6,
                        arm,
                        col,
                    )
                require(
                    abs(100 * sum(h > 0 for h in ranks) / n - float(m["pool_ceiling"])) < 1e-7, arm
                )
                require(sum(int(r["timeouts"]) for r in data.values()) == int(m["timeouts"]), arm)
                for t in (x for x in cell(timing) if x["arm"] == arm):
                    a = sorted(1000 * float(r[t["stage"]]) for r in data.values())
                    for col, val in [
                        ("mean_ms", mean(a)),
                        ("median_ms", pct(a, 0.5)),
                        ("p95_ms", pct(a, 0.95)),
                        ("p99_ms", pct(a, 0.99)),
                    ]:
                        require(abs(val - float(t[col])) < 0.00011, tag, arm, col)
                if arm == "Joint":
                    print(f"{tag}: {m['hits']}/{n} correct, {float(m['macro_f1']):.2f}% macro F1")
                    continue
                delta = [
                    (control[k]["first_hit"] == "1") - (data[k]["first_hit"] == "1") for k in refs
                ]
                c = comparisons[arm]
                loss, gain = delta.count(1), delta.count(-1)
                require((loss, gain) == (int(c["losses"]), int(c["gains"])), tag, arm)
                require(abs(100 * mean(delta) - float(c["drop_pp"])) < 1e-8, tag, arm)
                b = loss + gain
                prob = min(1, 2 * sum(math.comb(b, j) for j in range(min(loss, gain) + 1)) / 2**b)
                require(abs(prob - float(c["mcnemar_p"])) < 1e-10, tag, arm)
            adj = 0
            for i, c in enumerate(
                sorted(comparisons.values(), key=lambda x: float(x["mcnemar_p"]))
            ):
                adj = max(adj, min(1, (len(comparisons) - i) * float(c["mcnemar_p"])))
                require(abs(adj - float(c["holm_p"])) < 1e-9, tag, c["arm"])
    require(total == 97680, total)
    print(f"Validated {total:,} evaluation records and {len(tests)} paired comparisons.")


if __name__ == "__main__":
    verify()
