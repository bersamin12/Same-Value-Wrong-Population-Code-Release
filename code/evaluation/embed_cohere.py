#!/usr/bin/env python3
"""Compute the Cohere Embed v4 comparison on Amazon Bedrock.

stage5 embeds the D2 items with cohere.embed-v4:0. It uses search_document
for both queries and candidates, L2-normalizes vectors, and writes the
same manifest keys as the local freeze.

availability measures D1 retrieval for the external cohorts. It embeds
the pinned corpus as documents and the enriched queries as search_query,
records those settings, and ranks the target and foil by exhaustive cosine.
The corpus embedding can resume from completed parts.

Both commands use the shared spend ledger and stop paid calls at the budget ceiling.

    python embed_cohere.py stage5
    python embed_cohere.py availability --dry-run     # cost estimate only
    python embed_cohere.py availability               # embed corpus + score both cohorts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")
load_dotenv(".env")

# the protocol manifest hash check runs here

import runner as R                       # noqa: E402  Bedrock client + ledger + budget refusal
from embed_local import texts_for, arm   # noqa: E402  the one text-set and scoring definition
import build_pop_items as b              # noqa: E402
from availability import enriched_query, best_rank, clustered_recall, clustered_bury, driver, KS, DEEP  # noqa: E402  availability metrics

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl   MIMIC-IV stage-5 items
#   reports/m3/{eicu,nhanes}/stage5_m3e/stage5_items_*_resolvable_m3e.jsonl  external stage-5 items
#   reports/m3/{eicu,nhanes}/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json   clustering map
#   output/hier_rec_index_corpus/leaf_ids.json                              pinned corpus index ids
ITEMS = ROOT / "reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl"
OUT_V = ROOT / "reports/m3/mimic/EMBED_FREEZE_M3E_COHERE.npy"
OUT_J = ROOT / "reports/m3/mimic/EMBED_FREEZE_M3E_COHERE.json"
IDX = ROOT / "output/hier_rec_index_corpus"
CIDX = ROOT / "output/hier_rec_index_corpus_cohere"
PARTS = CIDX / "parts"

MODEL = "cohere.embed-v4:0"
RATE_IN = 0.12                        # $/Mtok, Cohere list price
BATCH = 96
TRUNC = 2048                          # chars per text, the same cut on both sides
PART_TEXTS = 960                      # 10 batches per resumable part file
ARM = "cohere_exact_offline"
SEED = 20260728                       # the analysis seed, fixed before scoring

COHORTS = {
    "eicu": ROOT / "reports/m3/eicu",
    "nhanes": ROOT / "reports/m3/nhanes",
}

def _embed(texts: list[str], input_type: str, tag: str) -> np.ndarray:
    """Embed texts in batches through Bedrock, checking and recording spend."""
    vecs = []
    for i in range(0, len(texts), BATCH):
        batch = [t[:TRUNC] for t in texts[i:i + BATCH]]
        with R._budget_lock:
            if R._spent >= R.BUDGET_USD:
                raise R.BudgetExhausted(f"ledger ${R._spent:.2f} >= ${R.BUDGET_USD}")
        t0 = time.time()
        for attempt in range(8):
            try:
                resp = R._rt.invoke_model(modelId=MODEL, body=json.dumps(
                    {"texts": batch, "input_type": input_type, "embedding_types": ["float"]}))
                break
            except Exception as exc:  # noqa: BLE001 Bedrock throttling; bounded backoff
                if "Throttling" not in type(exc).__name__ and "Throttling" not in str(exc):
                    raise
                wait = min(60.0, 2.0 * (2 ** attempt))
                print(f"  throttled; sleeping {wait:.0f}s (attempt {attempt + 1}/8)", flush=True)
                time.sleep(wait)
        else:
            raise SystemExit("Bedrock throttling persisted through 8 backoff attempts")
        vs = json.loads(resp["body"].read())["embeddings"]["float"]
        assert len(vs) == len(batch)
        est_tok = sum(len(t) for t in batch) // 4
        cost = est_tok * RATE_IN / 1e6
        total = R._charge(cost)
        with R._ledger_lock, open(R.LEDGER, "a") as f:
            f.write(json.dumps({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "protocol": R.PROTOCOL,
                "seat": "cohere_embed_v4", "model_id": MODEL, "stage": tag,
                "n_texts": len(batch), "dim": len(vs[0]), "input_type": input_type,
                "est_in_tok": est_tok, "cost_usd": round(cost, 6),
                "latency_s": round(time.time() - t0, 1), "conformant": True,
                "cum_spend_usd": round(total, 4)}) + "\n")
        vecs.extend(vs)
        print(f"  embedded {min(i + BATCH, len(texts))}/{len(texts)} "
              f"(ledger ${R._spent:.2f})", flush=True)
    m = np.asarray(vecs, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)

# ── command 1: the item-side freeze ─────────────────────────────────────────
def cmd_stage5() -> None:
    if not ITEMS.exists():
        raise SystemExit(f"{ITEMS} missing: build the stage-5 items first")
    items = [json.loads(l) for l in ITEMS.open() if l.strip()]
    for it in items:
        it["pax"] = b.patient_axes(it["patient"])
    allt, q = texts_for(items)
    text_list = sorted(allt)
    print(f"stage5: {len(items)} items, {len(text_list)} distinct texts, "
          f"embedding via Bedrock {MODEL} ...", flush=True)
    matrix = _embed(text_list, "search_document", "embed")
    emb = {t: v for t, v in zip(text_list, matrix)}
    np.save(OUT_V, matrix)
    arms = {"cosine_naive": arm(items, emb, q["naive"]),
            "cosine_enriched": arm(items, emb, q["enriched"])}
    OUT_J.write_text(json.dumps({
        "schema": "embed_freeze_m3_v1", "protocol": R.PROTOCOL,
        "embed_model": f"Cohere Embed v4 (Bedrock {MODEL}); SECOND ARM, "
                       "primary = local Qwen3-Embedding-8B",
        "dim": int(matrix.shape[1]), "input_type": "search_document (all texts, one pass)",
        "normalisation": "explicit L2", "truncation_chars": TRUNC,
        "items_file": str(ITEMS.relative_to(ROOT)),
        "items_sha256_16": hashlib.sha256(ITEMS.read_bytes()).hexdigest()[:16],
        "n_items": len(items),
        "text_index": {t: i for i, t in enumerate(text_list)},
        "vectors_sha256_16": hashlib.sha256(matrix.tobytes()).hexdigest()[:16],
        "cosine_arms": arms,
        "consistency_rule": "query and candidate vectors come from this SAME Cohere pass",
        "generated_on": str(date.today())}, indent=1))
    print(f"froze {OUT_V.relative_to(ROOT)} {matrix.shape} + manifest")
    for name, a_ in arms.items():
        print(f"  {name}: pairwise_accuracy {a_['pairwise_accuracy']} (n={a_['n']})")

# ── command 2: the second-encoder retrieval arm ─────────────────────────────
def _texts_from_graph(ids: list[str]) -> list[str]:
    drv = driver(os.environ["NEO4J_URI"])
    try:
        got: dict[str, str] = {}
        for i in range(0, len(ids), 2000):
            chunk = ids[i:i + 2000]
            for r in drv.execute_query(
                    "MATCH (r:Recommendation) WHERE r.id IN $ids RETURN r.id AS id, r.text AS text",
                    ids=chunk).records:
                got[r["id"]] = r["text"]
    finally:
        drv.close()
    missing = [i for i in ids if i not in got or not got[i]]
    if missing:
        raise SystemExit(f"{len(missing)} indexed recommendation(s) have no text, e.g. {missing[:3]}")
    return [got[i] for i in ids]

def build_corpus_matrix(ids: list[str], texts: list[str]) -> np.ndarray:
    """Embed the whole corpus index once, in resumable parts; parts already on disk are skipped."""
    PARTS.mkdir(parents=True, exist_ok=True)
    n_parts = (len(texts) + PART_TEXTS - 1) // PART_TEXTS
    for p in range(n_parts):
        out = PARTS / f"part_{p:04d}.npy"
        if out.exists():
            continue
        seg = texts[p * PART_TEXTS:(p + 1) * PART_TEXTS]
        mat = _embed(seg, "search_document", "c1_corpus_index")
        np.save(out, mat)
        print(f"  corpus part {p + 1}/{n_parts} embedded (ledger ${R._spent:.2f})", flush=True)
    mat = np.vstack([np.load(PARTS / f"part_{p:04d}.npy") for p in range(n_parts)])
    if mat.shape[0] != len(ids):
        raise SystemExit(f"corpus matrix rows {mat.shape[0]} != ids {len(ids)}")
    np.save(CIDX / "leaf_embeddings_cohere.npy", mat)
    (CIDX / "COHERE_INDEX_MANIFEST.json").write_text(json.dumps({
        "generated_by": "embed_cohere.py", "generated_on": str(date.today()),
        "model": MODEL, "dim": int(mat.shape[1]), "n_indexed": int(mat.shape[0]),
        "input_type": "search_document", "truncation_chars": TRUNC,
        "id_order": "identical to output/hier_rec_index_corpus/leaf_ids.json",
        "leaf_ids_sha256_16": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16],
        "vectors_sha256_16": hashlib.sha256(mat.tobytes()).hexdigest()[:16],
    }, indent=1))
    return mat

def score_cohort(cohort: str, ids: list[str], mat: np.ndarray) -> None:
    C = COHORTS[cohort]
    items_f = C / "stage5_m3e" / f"stage5_items_{cohort}_resolvable_m3e.jsonl"
    cmap = json.loads((C / "stage5_m3e" / "CHECKPOINT2_COMPONENT_MAP_M3E.json").read_text())
    items = [json.loads(l) for l in items_f.open() if l.strip()]
    pk2c = {pk: c["component_id"] for c in cmap["components"] for pk in c["ordered_pair_keys"]}

    qtexts = []
    for it in items:
        pax = b.patient_axes(it["patient"])
        qtexts.append(enriched_query(it["patient"], pax, it["param"]))
    qmat = _embed(qtexts, "search_query", f"c1_queries_{cohort}")

    rows = []
    for it, qv in zip(items, qmat):
        scores = mat @ qv
        order = [ids[p] for p in np.argsort(-scores)[:DEEP]]
        rows.append({"pair_key": it["pair_key"], "component_id": pk2c[it["pair_key"]],
                     ARM: {"gold": best_rank(order, it["candA"]["rec_id"]),
                           "foil": best_rank(order, it["candB"]["rec_id"])}})

    n = len(rows)
    g = [r[ARM]["gold"] for r in rows]
    f_ = [r[ARM]["foil"] for r in rows]
    rng = np.random.default_rng(SEED)
    result = {
        "generated_by": "embed_cohere.py", "generated_on": str(date.today()),
        "cohort": cohort, "arm": ARM, "model": MODEL, "retrieval_depth": DEEP,
        "query_input_type": "search_query", "corpus_input_type": "search_document",
        "note": ("second-encoder retrieval arm; the asymmetric input types are Cohere's retrieval "
                 "mode and differ from the one-pass search_document convention used for the "
                 "item-side freeze (recorded here). Same items, component map, depth, and metric "
                 "code as the primary availability result."),
        "n_decisions": n,
        "recall_at_k": {str(k): round(sum(1 for x in g if x is not None and x < k) / n, 4)
                        for k in KS},
        "bury_rate": round(sum(1 for x, y in zip(g, f_)
                               if x is not None and y is not None and y < x) / n, 4),
        "target_not_retrieved_at_depth": round(sum(1 for x in g if x is None) / n, 4),
        "median_gold_rank_1indexed": (None if all(x is None for x in g)
                                      else int(np.median([x + 1 for x in g if x is not None]))),
        "clustered": {"recall_at_k": clustered_recall(rows, pk2c, ARM, rng),
                      "bury": clustered_bury(rows, pk2c, ARM, rng)},
        "corpus_vectors_sha256_16": hashlib.sha256(mat.tobytes()).hexdigest()[:16],
    }
    out = C / "availability" / "COHERE_C1_ARM_M3.json"
    out.write_text(json.dumps(result, indent=1))
    avail = C / "availability" / "AVAILABILITY_RESULT_M3.json"
    doc = json.loads(avail.read_text())
    doc["cohere_second_encoder_arm"] = {"file": str(out.relative_to(ROOT)),
                                        "recall_at_5": result["clustered"]["recall_at_k"]["5"]}
    avail.write_text(json.dumps(doc, indent=1))
    print(f"[{cohort}] {ARM} R@5 {result['clustered']['recall_at_k']['5']} -> {out}", flush=True)

def cmd_availability(dry_run: bool) -> None:
    ids = json.loads((IDX / "leaf_ids.json").read_text())
    texts = _texts_from_graph(ids)
    est_tok = sum(len(t[:TRUNC]) for t in texts) // 4
    print(f"corpus: {len(texts)} texts, ~{est_tok/1e6:.2f}M tok, "
          f"est ${est_tok * RATE_IN / 1e6:.2f} (+queries ~$0.01)", flush=True)
    if dry_run:
        return
    mat = build_corpus_matrix(ids, texts)
    for cohort in sorted(COHORTS):
        score_cohort(cohort, ids, mat)
    print(f"done (ledger ${R._spent:.2f})", flush=True)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stage5", "availability"])
    ap.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="availability only: print the corpus cost estimate and stop")
    a = ap.parse_args()
    if a.cmd == "stage5":
        cmd_stage5()
    else:
        cmd_availability(a.dry_run)

if __name__ == "__main__":
    main()
