"""Score only complete paired cohorts. Preserve all partial records separately."""

from design import *


def run():
    tiny = int(os.getenv("SMALL_TEST", 0))
    out = results()
    if tiny:
        out = out / ("test" + str(tiny))
    keys = allkeys(tiny)
    db = dbopen(out)

    metrics = []
    checks = []
    paired = []
    timing = []
    changes = []
    times = ["T2", "T3", "T4", "T5", "T6", "other", "seconds"]
    rng = np.random.default_rng(SEED)

    def load(a):
        return {
            k: unpack(b)
            for k, b in db.execute(
                "select id,summary from records where d=? and p=? and arm=? order by id", (d, p, a)
            )
        }

    def hit(x):
        return x["scores"]["original"][0]

    with (out / "questions.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "dataset",
                "planner",
                "id",
                "arm",
                "split",
                "top1",
                "top2",
                "top3",
                "f1",
                "first_hit",
                "pool",
                "queries",
                "probes",
                "timeouts",
                "errors",
                "endpoint_exact",
                "retry",
                "failure",
                "query_hash",
            ]
            + times
        )
        for d, p in CELLS:
            ids = sorted(k for dd, pp, k, s in keys if (dd, pp) == (d, p))
            base = load("Joint")
            local = []
            for arm in A:
                valid = applicable(d, arm)
                m = base if arm == "Joint" else load(arm)
                want = ids if valid else []
                done = set(m) == set(want)
                tag = dict(dataset=d, planner=p, arm=arm)
                checks.append(
                    dict(
                        **tag,
                        expected=len(want),
                        saved=len(m),
                        complete=done,
                        status=(
                            "N/A - no indexed sameAs edges"
                            if not valid
                            else "complete" if done else "partial"
                        ),
                    )
                )
                for k, x in m.items():
                    vals = x["scores"]["original"]
                    assert abs(sum(x["timing"][t] for t in times[:-1]) - x["seconds"]) < 1e-5
                    writer.writerow(
                        [
                            d,
                            p,
                            k,
                            arm,
                            x["split"],
                            *vals[:5],
                            x["pool"],
                            x["queries"],
                            x["probes"],
                            x["timeouts"],
                            x["execution_errors"],
                            x["ep_order"]["original"],
                            x["retry"],
                            x["failure"],
                            x["cand_hash"],
                        ]
                        + [x["timing"][t] for t in times]
                    )
                if not valid or not done:
                    continue
                rows = list(m.values())
                for t in times:
                    a = np.array([x["timing"][t] for x in rows]) * 1000
                    timing.append(
                        dict(
                            **tag,
                            stage=t,
                            mean_ms=a.mean(),
                            median_ms=np.median(a),
                            p95_ms=np.percentile(a, 95),
                            p99_ms=np.percentile(a, 99),
                        )
                    )
                for part in ("all", "dev", "check", "multi_endpoint"):
                    rr = [
                        x
                        for x in rows
                        if part == "all"
                        or x["split"] == part
                        or (part == "multi_endpoint" and len(set(x["required"])) >= 2)
                    ]
                    if not rr:
                        continue
                    a = np.array([x["scores"]["original"][:5] for x in rr])
                    metrics.append(
                        dict(
                            **tag,
                            split=part,
                            n=len(rr),
                            hits=int(a[:, 0].sum()),
                            top1=100 * a[:, 0].mean(),
                            top2=100 * a[:, 1].mean(),
                            top3=100 * a[:, 2].mean(),
                            macro_f1=100 * a[:, 3].mean(),
                            pool_ceiling=100 * (a[:, 4] > 0).mean(),
                            endpoint_exact=100 * mean(x["ep_order"]["original"] for x in rr),
                            mean_calls=mean(x["queries"] + x["probes"] for x in rr),
                            mean_s=mean(x["seconds"] for x in rr),
                            timeouts=sum(x["timeouts"] for x in rr),
                            affected=sum(bool(x["timeouts"]) for x in rr),
                            errors=sum(x["execution_errors"] for x in rr),
                        )
                    )
                if arm == "Joint" or set(base) != set(ids):
                    continue
                dif = [hit(base[k]) - hit(m[k]) for k in ids]
                w = dif.count(1)
                l = dif.count(-1)
                n = w + l
                prob = min(1.0, sum(math.comb(n, j) for j in range(min(w, l) + 1)) * 2 / (2**n))
                dist = rng.multinomial(
                    len(ids), [w / len(ids), l / len(ids), max(0, 1 - n / len(ids))], size=4000
                )
                lo, hi = np.percentile((dist[:, 0] - dist[:, 1]) * 100 / len(ids), [2.5, 97.5])
                free = [
                    v for k, v in zip(ids, dif) if not base[k]["timeouts"] and not m[k]["timeouts"]
                ]
                local.append(
                    dict(
                        **tag,
                        n=len(ids),
                        baseline_top1=100 * mean(map(hit, base.values())),
                        variant_top1=100 * mean(map(hit, rows)),
                        drop_pp=100 * mean(dif),
                        losses=w,
                        gains=l,
                        ci_low=lo,
                        ci_high=hi,
                        mcnemar_p=prob,
                        timeout_free_n=len(free),
                        timeout_free_drop_pp=100 * mean(free) if free else None,
                        attempted_changed=sum(
                            base[k]["cand_hash"] != m[k]["cand_hash"] for k in ids
                        ),
                        answer_changed=sum(
                            base[k]["answers"][:1] != m[k]["answers"][:1] for k in ids
                        ),
                    )
                )
                for k, v in zip(ids, dif):
                    if v:
                        changes.append(
                            dict(
                                **tag,
                                id=k,
                                joint=hit(base[k]),
                                variant=hit(m[k]),
                                timeout_either=int(bool(base[k]["timeouts"] or m[k]["timeouts"])),
                            )
                        )
            family = sum(
                r["expected"] > 0 and r["arm"] != "Joint"
                for r in checks
                if r["dataset"] == d and r["planner"] == p
            )
            adj = 0
            for j, r in enumerate(sorted(local, key=lambda r: r["mcnemar_p"])):
                adj = max(adj, min(1, (family - j) * r["mcnemar_p"]))
                r["holm_p"] = adj
            paired.extend(local)
    total = sum(x["expected"] for x in checks)
    done = sum(x["saved"] for x in checks)
    assert (
        done
        == db.execute(
            "SELECT COUNT(*) FROM records WHERE arm IN (" + ",".join("?" for _ in A) + ")", A
        ).fetchone()[0]
    )
    db.close()
    status = dict(
        expected=total,
        done=done,
        complete=all(x["complete"] for x in checks),
        test=tiny,
        missing=total - done,
        na=[x for x in checks if not x["expected"]],
    )
    out = out / ("ablations" if len(A) > 1 else "control")
    out.mkdir(exist_ok=True)
    (out.parent / "questions.csv").replace(out / "questions.csv")
    write(out / "completeness.json", status)
    for name, data in [
        ("metrics", metrics),
        ("completeness", checks),
        ("paired", paired),
        ("constraint_drops", [x for x in paired if x["arm"].startswith("C")]),
        ("timing_ms", timing),
        ("changes", changes),
    ]:
        target = out / (name + ".csv")
        target.unlink(missing_ok=True)
        csvsave(target, data)
    title = "SMOKE TEST" if tiny else "COMPLETE" if status["complete"] else "PARTIAL"
    lines = [
        "# Frozen Joint · " + title,
        "",
        f"{done:,} / {total:,} eligible evaluations. No model selection. Only complete groups are scored.",
        "",
        "|Benchmark|Planner|Hits|Top-1 %|Top-2 %|Top-3 %|Macro F1 %|Mean ms|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in metrics:
        if r["arm"] == "Joint" and r["split"] == "all":
            lines.append(
                f"|{r['dataset']}|{r['planner']}|{r['hits']}/{r['n']}|{r['top1']:.2f}|{r['top2']:.2f}|{r['top3']:.2f}|{r['macro_f1']:.2f}|{1000*r['mean_s']:.0f}|"
            )
    lines += [
        "",
        "## Top-1 drop after removal (percentage points)",
        "",
        "Positive means removal hurt. Star indicates Holm-adjusted p below 0.05. N/A means no indexed sameAs links. Pending comparisons are blank.",
        "",
        "|Removed or relaxed|FKGQA Qwen|FKGQA LLM-A|Spider Qwen|Spider LLM-A|",
        "|---|---:|---:|---:|---:|",
    ]
    for a in A[1:]:
        fields = []
        for d, p in CELLS:
            r = next(
                (x for x in paired if (x["dataset"], x["planner"], x["arm"]) == (d, p, a)), None
            )
            fields.append(
                (f"{r['drop_pp']:+.2f}" + ("★" if r["holm_p"] < 0.05 else ""))
                if r
                else "" if applicable(d, a) else "N/A"
            )
        lines.append("|" + a + "|" + "|".join(fields) + "|")
    lines += [
        "",
        "Execution uses local graphs and frozen planner outputs. T1 is excluded. Empty pools score zero. See paired.csv for paired intervals and questions.csv for per-question timings.",
    ]
    text = "\n".join(lines)
    (out / "REPORT.md").write_text(text, encoding="utf8")
    print(text)
