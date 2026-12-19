"""Resume one paired replay, or all eligible removals, in an isolated work directory."""

import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="One ID per split per dataset")
    parser.add_argument("--ablations", action="store_true", help="Also run the matched removals")
    args = parser.parse_args()
    if not 1 <= args.workers <= 64:
        parser.error("Choose 1 to 64 workers")
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        STUDY_ENCODER_DEVICE="cpu",
        STUDY_QUERY_PRIORITY="normal",
        SMALL_TEST=str(int(args.smoke)),
    )
    import design as study
    import worker
    import report
    from filelock import FileLock

    study.verify()
    for d in study.N:
        study.prepare_local(d)
    if not args.ablations:
        report.A = ["Joint"]
    out = study.results()
    if args.smoke:
        out = out / "test1"
    out.mkdir(exist_ok=True)
    print("Replay directory", out, flush=True)
    with FileLock(out / "run.lock", timeout=0):
        db = study.dbopen(out)
        study.write(
            out / "runtime.json",
            dict(versions=study.versions(), workers=args.workers, seed=study.SEED),
        )
        saved = set(db.execute("SELECT d,p,id,arm FROM records"))
        enabled = {d: [a for a in report.A if study.applicable(d, a)] for d in study.N}
        jobs = [
            (d, p, k, a)
            for d, p, k, _ in study.allkeys(int(args.smoke))
            for a in enabled[d]
            if (d, p, k, a) not in saved
        ]
        print(len(jobs), "pending", flush=True)
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            futures = {pool.submit(worker.one, job): job for job in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                summary, detail, _ = future.result()
                with db:
                    db.execute(
                        "INSERT INTO records VALUES (?,?,?,?,?,?)",
                        (*futures[future], summary, detail),
                    )
                if i % 100 == 0:
                    print(i, "/", len(jobs), flush=True)
        db.close()
        report.run()


if __name__ == "__main__":
    main()
