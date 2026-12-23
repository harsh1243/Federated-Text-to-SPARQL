"""Rebuild or verify the transfer and biomedical study tables with Python 3.11+."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import unicodedata
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = HERE / "qald4"
T = HERE / "transfer"
SYSTEMS = ("Joint", "E13", "Repeat", "MCP", "Agentic")
NUMBERS = set(("integer decimal double float nonPositiveInteger negativeInteger long "
               "int short byte nonNegativeInteger unsignedLong unsignedInt unsignedShort "
               "unsignedByte positiveInteger").split())


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return list(map(json.loads, f)) if ".jsonl" in path.suffixes else list(csv.DictReader(f))


def paired(left, right):
    require(left.keys() == right.keys(), "Unmatched questions")
    won = sum(left[k] > right[k] for k in left)
    lost = sum(left[k] < right[k] for k in left)
    n = won + lost
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(won, lost) + 1)) / 2**n)
    return dict(wins=won, losses=lost, ties=len(left)-n, p=p)


def transfer():
    rows = read(T / "recovery.jsonl.gz")
    cells = read(T / "cells.csv")
    require(len(rows) == 4440 and len(cells) == 4, "Transfer totals")
    for dataset, n in (("fkgqa", 800), ("spider", 1420)):
        gold = read(HERE.parent / "study" / "data" / dataset / "references.jsonl.gz")
        # Match the control release's canonical answer serialization.
        digests = {}
        for x in gold:
            raw = json.dumps(sorted(x["answers"].items()), ensure_ascii=False, separators=(",", ":"))
            digests[x["id"]] = hashlib.sha256(raw.encode()).hexdigest()
        size = {x["id"]: sum(x["answers"].values()) for x in gold}
        for planner in ("LLMA", "Qwen"):
            def cell(x):
                return x["dataset"] == dataset and x["planner"] == planner

            summary, = filter(cell, cells)
            base = read(HERE / "records" / f"{dataset}_{planner}_Joint.csv.gz")
            old = {x["id"]: int(x["first_hit"]) == 1 for x in base}
            variant = list(filter(cell, rows))
            new = {x["id"]: x["signature"] == digests[x["id"]] for x in variant}
            require(len(base) == len(variant) == len(old) == n and
                    old.keys() == new.keys() == size.keys(), (dataset, planner))
            require(all(new[x["id"]] == (x["first_hit"] == 1) for x in variant), "First hit")
            stats = paired(new, old)
            f1 = statistics.mean(2*x["overlap"] / (size[x["id"]] + x["size"]) for x in variant)
            for key, value in dict(gained=stats["wins"], lost=stats["losses"], p=stats["p"],
                                   improved_f1=f1, baseline_top1=sum(old.values())/n,
                                   improved_top1=sum(new.values())/n,
                                   improved_timeout=sum(x["timeout"] for x in variant)/n,
                                   improved_executions=statistics.mean(x["calls"] for x in variant),
                                   max_executions=max(x["calls"] for x in variant)).items():
                require(math.isclose(float(summary[key]), value, abs_tol=1e-12), (dataset, planner, key))
            require(all(0 <= x["calls"] <= 14 for x in variant), "Admission budget")
            print(dataset, planner, sum(old.values()), "->", sum(new.values()), "of", n)
    adjusted = 0
    for k, x in enumerate(sorted(cells, key=lambda a: float(a["p"]))):
        adjusted = max(adjusted, min(1, (4-k)*float(x["p"])))
        require(math.isclose(adjusted, float(x["p_holm"])), "Holm adjustment")


def term(kind, value):
    if kind == "boolean":
        value = {"1": True, "true": True, "0": False, "false": False}[value.lower()]
    elif kind == "number":
        value = Decimal(value)
    elif kind == "string":
        value = unicodedata.normalize("NFC", value)
    return kind, value


def binding(v):
    kind = v["type"]
    if kind in ("literal", "typed-literal"):
        dt = v.get("datatype", "").removeprefix("http://www.w3.org/2001/XMLSchema#")
        kind = "number" if dt in NUMBERS else "boolean" if dt == "boolean" else "string"
    return term(kind, v["value"])


def score(record, gold, first):
    if record["status"] != "success":
        return 0, 0., 0., 0.
    result = record["result"]
    if "boolean" in result:
        answers = {("boolean", result["boolean"])}
    else:
        rows = result["results"]["bindings"]
        if first:
            column = result["head"]["vars"][0]
            answers = {binding(row[column]) for row in rows if column in row}
        elif any(len(row) != 1 for row in rows):
            return 0, 0., 0., 0.
        else:
            answers = {binding(next(iter(row.values()))) for row in rows}
    common = len(gold & answers)
    p = common / len(answers) if answers else float(not gold)
    r = common / len(gold) if gold else float(not answers)
    return int(answers == gold), p, r, 2*p*r/(p+r) if p+r else 0.


def biomedical():
    data = read(Q / "answers.jsonl.gz")
    ids = {f"{s}:{i}" for s in ("train", "test") for i in range(1, 26)}
    require(len(data) == 50 and {x["id"] for x in data} == ids, "QALD cohort")
    from qald4.selector import select
    candidates = read(Q / "candidates.jsonl.gz")
    selected = {x["id"]: select(x["plan"], x["base"], x["probes"]) for x in candidates}
    require(len(candidates) == 50 and selected.keys() == ids, "Candidate coverage")
    for x in data:
        require(selected[x["id"]] == x["Repeat"]["query"], x["id"])
    scores, totals, tests = [], [], []
    for mode in ("strict", "first"):
        hits = {}
        for name in SYSTEMS:
            hits[name] = {}
            for x in data:
                gold = {term(k, v) for k, v in x["gold"]}
                em, p, r, f = score(x[name], gold, mode == "first")
                hits[name][x["id"]] = em
                scores.append(dict(metric=mode, system=name, id=x["id"], status=x[name]["status"],
                                   exact=em, precision=p, recall=r, f1=f))
            for split in ("train", "test", "all"):
                group = [x for x in scores if x["system"] == name and x["metric"] == mode
                         and (split == "all" or x["id"].startswith(split))]
                means = {k: round(statistics.mean(x[k] for x in group), 8)
                         for k in ("exact", "precision", "recall", "f1")}
                totals.append(dict(metric=mode, system=name, split=split, n=len(group),
                                   hits=sum(x["exact"] for x in group), **means))
            print(mode, name, totals[-1]["hits"], "/ 50")
        for arm in ("Repeat", "E13", "Joint"):
            for opponent in ("MCP", "Agentic"):
                tests.append(dict(metric=mode, system=arm, opponent=opponent,
                                  **paired(hits[arm], hits[opponent])))
    return {"scores": scores, "accuracy": totals, "paired": tests}


def resources():
    costs = []
    for name, count in (("Joint", 50), ("MCP", 194), ("Agentic", 380)):
        calls = [x for x in read(Q / "usage.csv") if x["system"] == name]
        times = [x for x in read(Q / "latency.csv") if x["system"] == name]
        require(len(calls) == count and len(times) == 50 and
                len({x["id"] for x in times}) == 50 and
                {x["qid"] for x in calls} == {x["id"] for x in times}, name)
        tokens = cached = full = 0
        for x in calls:
            i, c, o = (int(x[k]) for k in ("input_tokens", "cached_tokens", "output_tokens"))
            require(0 <= c <= i and 0 <= int(x["reasoning_tokens"]) <= o, name)
            # Tenths of a dollar per million tokens, with long-context rates per request.
            a, b, d = (40, 2, 150) if i > 272000 else (20, 1, 100)
            tokens += i + o
            cached += (i-c)*a + c*b + o*d
            full += i*a + o*d
        if name == "Joint":
            for x in times:
                total = sum(float(x[k]) for k in ("T1", "downstream", "T7"))
                require(math.isclose(total, float(x["reconstructed"])), x["id"])
        seconds = [float(x["reconstructed"] or x["active"]) for x in times]
        costs.append(dict(system=name, calls=count, tokens=tokens, estimated_usd=cached/1e7,
                          no_cache_usd=full/1e7, mean_s=round(statistics.mean(seconds), 4),
                          median_s=round(statistics.median(seconds), 4)))
    return costs


def run(write=False):
    for line in (HERE / "STUDY_SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if write and name in {"qald4/" + f + ".csv" for f in ("scores", "accuracy", "paired", "resources")}:
            continue
        require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected, name)
    transfer()
    for name, rows in dict(biomedical(), resources=resources()).items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = Q / (name + ".csv")
        if write:
            path.write_bytes(buf.getvalue().encode())
        else:
            require(path.read_bytes() == buf.getvalue().encode(), path)
    print("Verified transfer and biomedical tables.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate QALD-4 CSV tables")
    run(parser.parse_args().write)
