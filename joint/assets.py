"""Frozen inputs, environment and cached catalog vectors."""

import os, sys, hashlib, sqlite3, gzip, json, random, zipfile, time, re
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "work" / "joint"
S = PROJECT / "study"
sys.path.insert(0, str(S))
import study

cleaned = study.D
import numpy as np
from hybrid_retrieval import Encoder
from improved_grounding import ImprovedIndex
from improvement_config import FAST, RETRY, MAX_QUERY_SECONDS, MAX_QUESTION_SECONDS

SEED = 20261127
CFG = "improved_without_soft_parent"
FLAGS = study.IMPROVED_CONFIGS[CFG]
assert FLAGS == set(
    "adaptive_retrieval adaptive_retry entity_aware full_pool_rerank joint_options scope_aware".split()
)
assert (
    FAST.seeds,
    FAST.linked,
    RETRY.seeds,
    RETRY.linked,
    FAST.executions,
    RETRY.executions,
    MAX_QUERY_SECONDS,
    MAX_QUESTION_SECONDS,
) == (24, 24, 36, 28, 8, 6, 15, 55)
N = {"fkgqa": 800, "spider": 1420}
P = ["Qwen", "LLMA"]


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, x):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2, default=str))
    t.replace(p)


def path(d, p):
    return PROJECT / "plans" / f"{d}_{p}.json.gz"


def cohort(d):
    return S / "data" / d


def split(q):
    key = " ".join(re.findall(r"\w+", q.casefold()))
    return (
        "dev"
        if int(hashlib.sha256((str(SEED) + "|" + key).encode()).hexdigest(), 16) % 4 == 0
        else "check"
    )


def unique(rows):
    rows = list(rows)
    z = {r["id"]: r for r in rows}
    assert len(rows) == len(z)
    return z


@lru_cache(None)
def plans(d, p):
    return unique(json.loads(gzip.decompress(path(d, p).read_bytes())))


@lru_cache(None)
def refs(d):
    with gzip.open(cohort(d) / "references.jsonl.gz", "rt") as f:
        return unique(map(json.loads, f))


@lru_cache(None)
def components(d):
    return read(cohort(d) / "components.json")


def verify():
    for d, n in N.items():
        assert len(refs(d)) == n
        for p in P:
            assert set(plans(d, p)) == set(refs(d))
        assert all(
            plans(d, "LLMA")[k]["question"] == v["question"] for k, v in plans(d, "Qwen").items()
        )


def versions():
    return dict(
        python=sys.version,
        **{
            n: version(n)
            for n in (
                "numpy",
                "pyoxigraph",
                "torch",
                "transformers",
                "tokenizers",
                "filelock",
                "safetensors",
                "huggingface-hub",
            )
        },
    )


def fingerprint():
    x = {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    for file in [
        *sorted((S / "engine").glob("*.py")),
        *sorted((PROJECT / "plans").glob("*.gz")),
        S / "study.py",
    ]:
        x[str(file.relative_to(PROJECT))] = digest(file)
    x.update(versions())
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def results():
    out = ROOT / "runs" / fingerprint()
    out.mkdir(parents=True, exist_ok=True)
    return out


class SharedEncoder(Encoder):
    # Preserve original tokenization, batch shape and float32. Single queries still use Encoder.query.
    def encode(self, texts):
        if len(texts) <= 1:
            return super().encode(texts)
        key = hashlib.sha256(json.dumps([versions(), texts], sort_keys=True).encode()).hexdigest()
        p = ROOT / "vectors" / (key + ".npy")
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            t = p.with_suffix("." + str(os.getpid()) + ".npy")
            np.save(t, super().encode(texts), allow_pickle=False)
            t.replace(p)
        return np.load(p, mmap_mode="r", allow_pickle=False)


def clean_path(d):
    return ROOT / "neutral_indexes_v1" / (d + ".sqlite")


def neutral_index(d):
    import tempfile
    from s4_endpoint_index import build_index

    out = clean_path(d)
    out.parent.mkdir(exist_ok=True)
    with sqlite3.connect((cohort(d) / "index.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        ep = dict(db.execute("select id,url from endpoint order by id"))
    if not out.exists():
        print("Building graph-only index", d, flush=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp, zipfile.ZipFile(
            cohort(d) / "graphs.zip"
        ) as z:
            registry = [(url, Path(z.extract(str(i) + ".ttl", tmp))) for i, url in ep.items()]
            build_index(out, registry, prefer_local_type=True, check_identity=False)
    with sqlite3.connect(out.as_uri() + "?mode=ro", uri=True) as db:
        assert dict(db.execute("select id,url from endpoint")) == ep
        assert db.execute("pragma quick_check").fetchone() == ("ok",)
        assert db.execute("select count(*) from identity_conflict").fetchone() == (0,)
        assert db.execute("select count(*) from route").fetchone()[0] > 0
    print("Verified neutral index", d, digest(out), flush=True)


def build(d, enc):
    return ImprovedIndex(clean_path(d), S / "encoder", encoder=enc)


def prepare_local(d):
    study.prepare(cohort(d), ROOT / "snap" / d)
    neutral_index(d)
