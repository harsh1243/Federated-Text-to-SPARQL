from policy import *
import csv, statistics, zlib
from itertools import product
from statistics import mean

CELLS = list(product(N, P))


def csvsave(path, rows):
    rows = list(rows)
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf8", newline="") as f:
        obj = csv.DictWriter(f, keys)
        obj.writeheader()
        obj.writerows(rows)


def dbopen(out):
    db = sqlite3.connect(out / "progress.sqlite", timeout=60)
    db.execute("pragma journal_mode=WAL")
    db.execute("pragma synchronous=NORMAL")
    db.execute(
        "create table if not exists records(d text,p text,id text,arm text,summary blob,detail blob,primary key(d,p,id,arm))"
    )
    return db


def unpack(b):
    return json.loads(zlib.decompress(b))


def allkeys(tiny=False):
    # Paired across planners. IDs from the same normalized question share a partition.
    keys = []
    for d in N:
        items = sorted(plans(d, P[0]))
        random.Random(SEED).shuffle(items)
        for sub in ("dev", "check"):
            chosen = [k for k in items if split(plans(d, P[0])[k]["question"]) == sub]
            if tiny:
                chosen = chosen[:tiny]
            for key in chosen:
                for p in P:
                    keys.append((d, p, key, sub))
    random.Random(SEED + 1).shuffle(keys)
    return keys
