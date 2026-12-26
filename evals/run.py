"""Retrieval eval, no LLM needed. Usage: python -m evals.run bm25 dense hybrid rerank"""
import json
import sys
from pathlib import Path

from app import store
from app.ingest import main as ingest

samples = json.loads(Path("evals/golden.json").read_text(encoding="utf-8"))["rag_samples"]
modes = sys.argv[1:] or ["bm25", "dense", "hybrid", "rerank"]
store.settings.search_mode = "bm25" if modes == ["bm25"] else "rerank"
ingest("data")
for mode in modes:
    ranks = []
    for s in samples:
        sources = [d["source"].rsplit(".", 1)[0] for d in store.search(s["question"], 5, mode)]
        ranks.append(sources.index(s["domain"]) + 1 if s["domain"] in sources else 0)
    n = len(ranks)
    print(f"{mode:7} hit@1={sum(r == 1 for r in ranks)/n:.2f} hit@5={sum(r > 0 for r in ranks)/n:.2f} "
          f"MRR={sum(1/r for r in ranks if r)/n:.2f} (n={n})")
