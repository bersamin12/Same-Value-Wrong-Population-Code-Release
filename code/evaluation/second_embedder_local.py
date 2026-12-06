#!/usr/bin/env python3
"""Compare two additional dense encoder families on D1 retrieval locally.

Score target recall at depth k, the strict foil-bury rate, and the two D2
cosine arms. Use the same pinned recommendation index and decisions for
each encoder. Reuse frozen vectors for Qwen3-Embedding-8B and encode the
full index and queries for the two additional models with sentence-transformers.

    python second_embedder_local.py --smoke   # load and verify every frozen input; no model, no GPU
    python second_embedder_local.py           # full local run (GPU)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

import build_pop_items as b                 # patient_axes
from embed_local import texts_for, arm      # the one text-set and arm-scoring definition
from availability import driver, GRAPH_URI, EXPECT_GUIDELINES

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl   decisions
#   reports/m3/mimic/EMBED_FREEZE_M3E.{json,npy}                            local Qwen query vectors
#   reports/m3/embed_local/corpus_recs_local.npz                            local Qwen corpus vectors
#   output/hier_rec_index_corpus/                                           pinned index ids
ITEMS = Path("reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl")
FREEZE_J = Path("reports/m3/mimic/EMBED_FREEZE_M3E.json")
FREEZE_V = Path("reports/m3/mimic/EMBED_FREEZE_M3E.npy")
IDX = Path("output/hier_rec_index_corpus")
RECS_NPZ = Path("reports/m3/embed_local/corpus_recs_local.npz")
OUT = Path("reports/m3/mimic/availability/SECOND_EMBEDDER_LOCAL_M3.json")

# per-model (batch_size, max_seq_length cap): BGE-M3's default 8k window does not fit a 20 GB
# card on the longest recommendation texts, so it is capped at 1024 tokens (recorded in the report)
MODELS = {
    "sentence-transformers/all-MiniLM-L12-v2": (128, None),
    "BAAI/bge-m3": (16, 1024),
}
KS = [1, 5, 10, 20, 50, 100, 200]
DEPTH = max(KS)


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_items() -> list[dict]:
    items = [json.loads(l) for l in ITEMS.open() if l.strip()]
    for it in items:
        it["pax"] = b.patient_axes(it["patient"])
    return items


def load_index_texts() -> tuple[list[str], list[str], np.ndarray]:
    """Load the pinned index IDs, graph text, and matching local Qwen vectors.

    Verify the index manifest and align the sidecar matrix to the index IDs.
    Queries and recommendations then use vectors from the same local encoder.
    """
    man = json.loads((IDX / "INDEX_MANIFEST.json").read_text())
    ids = json.loads((IDX / "leaf_ids.json").read_text())
    if hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] != man["leaf_ids_sha256_16"]:
        raise SystemExit("leaf_ids.json does not match INDEX_MANIFEST")
    if man["graph_uri"] != GRAPH_URI or man["n_guidelines"] != EXPECT_GUIDELINES:
        raise SystemExit(f"pinned index is from {man['graph_uri']} ({man['n_guidelines']} guidelines), "
                         f"not the pinned graph")

    drv = driver(GRAPH_URI)
    with drv.session() as s:
        rows = s.run("MATCH (r:Recommendation) RETURN r.id AS id, r.text AS text").data()
    drv.close()
    id2text = {r["id"]: (r["text"] or "") for r in rows}
    missing = [i for i in ids if i not in id2text or not id2text[i].strip()]
    if missing:
        raise SystemExit(f"{len(missing)} indexed recommendation(s) have no text in the graph, "
                         f"e.g. {missing[:3]}")

    npz = np.load(RECS_NPZ, allow_pickle=False)
    local = {str(i): v for i, v in zip(npz["ids"], npz["vecs"].astype(np.float32))}
    absent = [i for i in ids if str(i) not in local]
    if absent:
        raise SystemExit(f"{len(absent)} index leaf ids absent from the local corpus side-car, "
                         f"e.g. {absent[:3]}; refusing a mixed-space ranking")
    mat = np.stack([local[str(i)] for i in ids])
    return ids, [id2text[i] for i in ids], mat


def availability_metrics(index_ids: list[str], index_mat: np.ndarray, qvecs: np.ndarray,
                         items: list[dict]) -> dict:
    """R@k of candA and the strict foil-bury rate (candB ranked above candA)."""
    pos_of = {rid: i for i, rid in enumerate(index_ids)}
    gold_ranks, foil_ranks = [], []
    for it, q in zip(items, qvecs):
        s = index_mat @ q
        order = np.argsort(-s)[:DEPTH]
        rank = {int(i): r for r, i in enumerate(order)}
        gold_ranks.append(rank.get(pos_of.get(it["candA"]["rec_id"], -1)))
        foil_ranks.append(rank.get(pos_of.get(it["candB"]["rec_id"], -1)))
    n = len(items)
    retrieved = [g for g in gold_ranks if g is not None]
    return {
        "n_decisions": n,
        "recall_at_k": {str(k): round(sum(1 for g in gold_ranks if g is not None and g < k) / n, 4)
                        for k in KS},
        "strict_bury_rate": round(sum(1 for g, f in zip(gold_ranks, foil_ranks)
                                      if g is not None and f is not None and f < g) / n, 4),
        "target_not_retrieved_at_depth": round(sum(1 for g in gold_ranks if g is None) / n, 4),
        "median_gold_rank_1indexed": (int(np.median([g + 1 for g in retrieved])) if retrieved else None),
    }


def encode_local(model_name: str, texts: list[str], batch: int, max_len: int | None):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    if max_len is not None:
        m.max_seq_length = max_len
    rev = getattr(getattr(m, "model_card_data", None), "base_model_revision", None)
    vecs = m.encode(texts, batch_size=batch, convert_to_numpy=True,
                    normalize_embeddings=True, show_progress_bar=True)
    return m, rev, vecs.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="load and verify every frozen input; no model load, no GPU, no write")
    a = ap.parse_args()

    items = load_items()
    allt, q = texts_for(items)

    fz = json.loads(FREEZE_J.read_text())
    fvec = np.load(FREEZE_V)
    if hashlib.sha256(fvec.tobytes()).hexdigest()[:16] != fz["vectors_sha256_16"]:
        raise SystemExit(f"{FREEZE_V.name} does not match its declared hash")
    if set(fz["text_index"]) != set(allt):
        raise SystemExit("frozen text set does not match the current items")
    if fz["n_items"] != len(items):
        raise SystemExit(f"{len(items)} items but the freeze declares {fz['n_items']}")

    index_ids, index_texts, qwen_mat = load_index_texts()
    qwen_emb = {t: fvec[i] for t, i in fz["text_index"].items()}
    qwen_qvecs = np.stack([qwen_emb[q["enriched"][id(it)]] for it in items])

    print(f"items {len(items)} | distinct texts {len(allt)} | index recs {len(index_ids)}")
    if a.smoke:
        print("SMOKE OK: items, frozen text set, freeze hashes, pinned index and graph all verified.")
        return

    report = {
        "generated_by": "second_embedder_local.py", "generated_on": str(date.today()),
        "local_only": True, "network_calls": 0,
        "items_file": str(ITEMS), "items_sha256_16": sha16(ITEMS), "n_items": len(items),
        "freeze_manifest": str(FREEZE_J), "freeze_vectors_sha256_16": fz["vectors_sha256_16"],
        "index_dir": str(IDX), "index_n": len(index_ids),
        "ks": KS, "depth": DEPTH,
        "baseline_qwen": {
            "embed_model": fz["embed_model"], "dim": fz["dim"],
            "arms": fz["cosine_arms"],
            "availability_enriched": availability_metrics(index_ids, qwen_mat, qwen_qvecs, items),
        },
        "local_encoders": {},
    }

    for model, (batch, max_len) in MODELS.items():
        print(f"\n=== {model} (batch {batch}, max_len {max_len}) ===", flush=True)
        texts_needed = list(dict.fromkeys(list(allt) + index_texts))
        m, rev, vecs = encode_local(model, texts_needed, batch, max_len)
        emb = {t: v for t, v in zip(texts_needed, vecs)}
        idx_mat = np.stack([emb[t] for t in index_texts])
        qvecs = np.stack([emb[q["enriched"][id(it)]] for it in items])
        report["local_encoders"][model] = {
            "dim": int(vecs.shape[1]), "revision": rev,
            "max_seq_length": int(m.max_seq_length), "batch_size": batch,
            "arms": {"cosine_naive": arm(items, emb, q["naive"]),
                     "cosine_enriched": arm(items, emb, q["enriched"])},
            "availability_enriched": availability_metrics(index_ids, idx_mat, qvecs, items),
        }
        del m
        import torch
        torch.cuda.empty_cache()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    for name, r in report["local_encoders"].items():
        av = r["availability_enriched"]
        print(f"  {name}: cosine_enriched acc {r['arms']['cosine_enriched']['pairwise_accuracy']:.4f}  "
              f"R@5 {av['recall_at_k']['5']}  R@20 {av['recall_at_k']['20']}  "
              f"bury {av['strict_bury_rate']}")


if __name__ == "__main__":
    main()
