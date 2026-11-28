"""Produce ranked federated queries for a saved plan or a new question."""
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"study"))
from study import ROOT, prepare
from compiler import compile_template
from hybrid_retrieval import HybridIndex, predict_hybrid
from hybrid_rerank import rerank_order
from s4_final_eval import CachedExecutor

BLOCKS = re.compile(r'\s*```sparql\s*\n(.+?)\n```\s*```json\s*\n(.+?)\n```\s*', re.S)

def validate(text):
    found = BLOCKS.fullmatch(text)
    if not found:
        raise ValueError('Expected one SPARQL block and one JSON block')
    skeleton, payload = found.groups()
    if re.search(r'(?im)^\s*(?:PREFIX|BASE)\b|\b(?:SERVICE|GRAPH)\s+<|<https?://', skeleton):
        raise ValueError('Skeleton includes physical schema or endpoint identifiers')
    slots = json.loads(payload)
    if not isinstance(slots, dict) or slots.keys() - {'properties', 'classes', 'entities'}:
        raise ValueError('Unexpected slot categories')
    used = set(re.findall(r'\?[A-Za-z_][A-Za-z0-9_]*', skeleton))
    declared = set()
    for role in slots.values():
        if not isinstance(role, dict) or role.keys() - used or declared.intersection(role):
            raise ValueError('Slot is missing from the skeleton or has multiple roles')
        if any(not isinstance(description, str) or not description.strip()
               for description in role.values()):
            raise ValueError('Slot descriptions must be nonempty strings')
        declared.update(role)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["fkgqa", "spider"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--id", help="Use a released question and its frozen plan")
    source.add_argument("--question", help="Generate a plan for this question")
    parser.add_argument("--model", default="claude-sonnet-5-5")
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    data = ROOT / "data" / args.dataset
    if args.id:
        item = next((r for r in json.loads((data/"plans.json").read_bytes()) if r["id"] == args.id), None)
        if item is None:
            parser.error("Unknown question ID")
    else:
        sys.path.append(str(ROOT.parent/"assisted"))
        from gateway import gateway
        prompt = (ROOT.parent/"prompts"/"llm_a.txt").read_text(encoding="utf8")
        reply = gateway(prompt,[{"role":"user","content":args.question}],[],model=args.model)
        plan = "\n".join(b["text"] for b in reply["content"] if b["type"]=="text").strip()
        validate(plan)
        item = {"question":args.question,"llm_a":plan}
    snapshot = args.work / args.dataset
    prepare(data,snapshot)
    index = HybridIndex(data/"index.sqlite",ROOT/"encoder")
    try:
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE answers(key TEXT PRIMARY KEY,status TEXT,answer BLOB)")
            executor = CachedExecutor(snapshot,args.dataset,db)
            try:
                pool,attempts = predict_hybrid(item,index,compile_template,executor)
                order = rerank_order(item,pool,index.catalogs)
            finally:
                executor.close()
        print(json.dumps({"question":item["question"],"plan":item["llm_a"],"attempts":dict(attempts),
                          "candidates":[pool[i] for i in order]},ensure_ascii=False,indent=2))
    finally:
        index.close()


if __name__=="__main__":
    main()
