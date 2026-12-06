#!/usr/bin/env python3
"""Re-rank dense retrieval with a local cross-encoder for the D3 comparator.

Retrieve a cosine pool, score each query-passage pair, and keep the top k
by cross-encoder score. The study compares 50, 100, and 200 candidate pools
at k=20. The primary pool has 200 candidates because retrieval recall
continues to rise at that depth. Record the model revision in the manifest.

    python rerank_arm.py          # self-test: does it actually reorder?
"""
from __future__ import annotations

import os
import threading

MODELS = {
    "bge-reranker-v2-m3": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
    "bge-reranker-base": ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),
}
DEFAULT_MODEL = "bge-reranker-v2-m3"
POOL_LADDER = (50, 100, 200)
PRIMARY_POOL = 200
MAX_LENGTH = 512
BATCH = int(os.environ.get("RERANK_BATCH", "64"))


_MODEL_LOCK = threading.Lock()
_MODELS_LOADED: dict = {}


def _model(name: str):
    """Load the pinned local CrossEncoder once per process.

    A lock keeps worker threads from loading the same weights concurrently.
    """
    m = _MODELS_LOADED.get(name)
    if m is not None:
        return m
    with _MODEL_LOCK:
        m = _MODELS_LOADED.get(name)          # re-check: another thread may have built it while we waited
        if m is None:
            from sentence_transformers import CrossEncoder
            repo, rev = MODELS[name]
            m = CrossEncoder(repo, revision=rev, max_length=MAX_LENGTH, local_files_only=True)
            _MODELS_LOADED[name] = m
    return m


def provenance(name: str = DEFAULT_MODEL) -> dict:
    """Everything the run manifest needs to identify this component."""
    import torch
    repo, rev = MODELS[name]
    return {"repo": repo, "revision": rev, "max_length": MAX_LENGTH, "batch": BATCH,
            "torch": torch.__version__,
            "device": ("cuda:" + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
            "dtype": str(next(_model(name).model.parameters()).dtype)}


def score(query: str, passages: list[str], name: str = DEFAULT_MODEL) -> list[float]:
    """Return raw cross-encoder scores for query-passage pairs.

    A score depends on the query, passage, and model, so overlapping pools
    can reuse it even when the pool size or scope changes.
    """
    if not passages:
        return []
    return [float(s) for s in _model(name).predict([(query, p) for p in passages],
                                                   batch_size=BATCH, show_progress_bar=False)]


def order_by(scores: list[float], k: int) -> list[int]:
    """Top-k indices, best first, ties keeping the incoming (cosine) order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def rerank(query: str, passages: list[str], k: int, name: str = DEFAULT_MODEL) -> list[int]:
    """Return the top-k passage indices by cross-encoder score, preserving cosine order for ties."""
    if not passages:
        return []
    scores = _model(name).predict([(query, p) for p in passages], batch_size=BATCH,
                                  show_progress_bar=False)
    order = sorted(range(len(passages)), key=lambda i: (-float(scores[i]), i))
    return order[:k]


def rerank_units(query: str, units: list[tuple], k: int, text_at: int = -1,
                 name: str = DEFAULT_MODEL) -> list[tuple]:
    """Rerank the arm's own unit tuples in place of raw text. `text_at` is the index of the text
    element inside each tuple (the arms use (rec_id, action, text) and (rec_id, text) shapes)."""
    idx = rerank(query, [str(u[text_at]) for u in units], k, name)
    return [units[i] for i in idx]


if __name__ == "__main__":
    q = ("Patient with eGFR 28 mL/min/1.73m2 and albuminuria. Which guideline actions are directed "
         "for this patient?")
    pool = [
        "Aspirin 81 mg daily is reasonable for secondary prevention after myocardial infarction.",
        "In adults with type 2 diabetes, metformin remains first-line pharmacotherapy.",
        "Refer to a nephrologist when eGFR falls below 30 mL/min/1.73 m2.",
        "Echocardiography is recommended for the assessment of valvular regurgitation severity.",
        "Avoid NSAIDs in patients with an eGFR below 30 mL/min/1.73 m2.",
        "Screen for atrial fibrillation in adults aged 65 years or older.",
    ]
    top = rerank(q, pool, k=3)
    print("cosine order (as given):", list(range(len(pool)))[:3])
    print("reranked top-3 indices :", top)
    for i in top:
        print("   ", pool[i][:90])
    assert top != list(range(3)), "reranker did not reorder; the arm is invalid"
    print("\nprovenance:", provenance())
    print("rerank_arm smoke OK")
