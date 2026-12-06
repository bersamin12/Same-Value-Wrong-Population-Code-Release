#!/usr/bin/env python3
"""Measure D1 retrieval availability with Okapi BM25 on the CPU.

Use the same decisions, enriched queries, pinned recommendation texts, and
metrics as second_embedder_local.py so the sparse and dense results can
be compared. Score scikit-learn term counts with k1=1.5 and b=0.75.
All text processing runs locally.

    python bm25_arm.py
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from sklearn.feature_extraction.text import CountVectorizer

from embed_local import texts_for
from second_embedder_local import DEPTH, ITEMS, KS, load_index_texts, load_items, sha16

OUT = Path("reports/m3/mimic/availability/BM25_ARM_M3.json")
K1, Bp = 1.5, 0.75


def build_bm25(texts: list[str]):
    vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w\w+\b", stop_words="english")
    X = csc_matrix(vec.fit_transform(texts), dtype=np.float32)
    N, _ = X.shape
    dl = np.asarray(X.sum(axis=1)).ravel()
    df = np.asarray((X > 0).sum(axis=0)).ravel()
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)
    kdoc = K1 * (1.0 - Bp + Bp * dl / dl.mean())
    analyzer, vocab = vec.build_analyzer(), vec.vocabulary_

    def scores(query: str) -> np.ndarray:
        s = np.zeros(N, dtype=np.float32)
        for tok in analyzer(query):
            c = vocab.get(tok)
            if c is None:
                continue
            tf = np.asarray(X.getcol(c).todense(), dtype=np.float32).ravel()
            nz = tf > 0
            s[nz] += idf[c] * (tf[nz] * (K1 + 1.0)) / (tf[nz] + kdoc[nz])
        return s

    return scores


def main() -> None:
    items = load_items()
    _, q = texts_for(items)
    index_ids, index_texts, _ = load_index_texts()
    pos_of = {rid: i for i, rid in enumerate(index_ids)}
    scores = build_bm25(index_texts)
    print(f"items {len(items)} | index recs {len(index_ids)}", flush=True)

    # identical metric definitions to second_embedder_local.availability_metrics()
    gold_ranks, foil_ranks = [], []
    for j, it in enumerate(items, 1):
        s = scores(q["enriched"][id(it)])
        order = np.argsort(-s)[:DEPTH]
        rank = {int(i): r for r, i in enumerate(order)}
        gold_ranks.append(rank.get(pos_of.get(it["candA"]["rec_id"], -1)))
        foil_ranks.append(rank.get(pos_of.get(it["candB"]["rec_id"], -1)))
        if j % 25 == 0:
            print(f"  scored {j}/{len(items)}", flush=True)
    n = len(items)
    retrieved = [g for g in gold_ranks if g is not None]
    avail = {
        "n_decisions": n,
        "recall_at_k": {str(k): round(sum(1 for g in gold_ranks if g is not None and g < k) / n, 4)
                        for k in KS},
        "strict_bury_rate": round(sum(1 for g, f in zip(gold_ranks, foil_ranks)
                                      if g is not None and f is not None and f < g) / n, 4),
        "target_not_retrieved_at_depth": round(sum(1 for g in gold_ranks if g is None) / n, 4),
        "median_gold_rank_1indexed": (int(np.median([g + 1 for g in retrieved])) if retrieved else None),
    }

    report = {
        "generated_by": "bm25_arm.py", "generated_on": str(date.today()),
        "local_only": True, "network_calls": 0,
        "retriever": f"BM25 Okapi (k1={K1}, b={Bp}) over recommendation texts, scikit-learn counts",
        "items_file": str(ITEMS), "items_sha256_16": sha16(ITEMS), "n_items": n,
        "index_n": len(index_ids), "ks": KS, "depth": DEPTH,
        "availability_enriched": avail,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    print(f"  BM25: R@5 {avail['recall_at_k']['5']}  R@20 {avail['recall_at_k']['20']}  "
          f"bury {avail['strict_bury_rate']}")


if __name__ == "__main__":
    main()
