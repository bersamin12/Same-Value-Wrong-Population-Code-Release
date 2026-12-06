#!/usr/bin/env python3
"""Measure whether D1 retrieval finds the applicable recommendation.

Use the frozen query vectors shared with the D2 cosine comparator. Score
each decision against the pinned recommendation index with exhaustive
cosine, the primary result. Compare it with Neo4j's approximate vector
index and a two-level index that merges recommendation hits with chunk
hits mapped to their parent recommendations.

For each cohort, report recall at depth k, median target rank, how often
the foil ranks above the target, and component-clustered percentile intervals.

    NEO4J_URI=bolt://localhost:7688 python availability.py mimic
    NEO4J_URI=bolt://localhost:7688 python availability.py eicu
    NEO4J_URI=bolt://localhost:7688 python availability.py nhanes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
from dotenv import load_dotenv

import build_pop_items as b          # patient_axes: the population-axis descriptor of a record

load_dotenv(".env")

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl   MIMIC-IV decisions
#   reports/m3/mimic/PAIR_CLUSTER_MAP_M3E.json                              MIMIC-IV component map
#   reports/m3/mimic/EMBED_FREEZE_M3E.{json,npy}                            MIMIC-IV query vectors
#   reports/m3/{eicu,nhanes}/stage5_m3e/stage5_items_*_resolvable_m3e.jsonl  external decisions
#   reports/m3/{eicu,nhanes}/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json   external component maps
#   reports/m3/{eicu,nhanes}/EMBED_FREEZE_{EICU,NHANES}_M3E.{json,npy}      external query vectors
#   output/hier_rec_index_corpus/                                           pinned recommendation index
#   reports/corpus/INDEX_EQUIVALENCE.json                                   encoder attestation
COHORTS = {
    "mimic": dict(items="reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl",
                  cmap="reports/m3/mimic/PAIR_CLUSTER_MAP_M3E.json",
                  freeze="reports/m3/mimic/EMBED_FREEZE_M3E", out="reports/m3/mimic/availability"),
    "eicu": dict(items="reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl",
                 cmap="reports/m3/eicu/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json",
                 freeze="reports/m3/eicu/EMBED_FREEZE_EICU_M3E", out="reports/m3/eicu/availability"),
    "nhanes": dict(items="reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl",
                   cmap="reports/m3/nhanes/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json",
                   freeze="reports/m3/nhanes/EMBED_FREEZE_NHANES_M3E", out="reports/m3/nhanes/availability"),
}
IDX = Path("output/hier_rec_index_corpus")
ATTEST = Path("reports/corpus/INDEX_EQUIVALENCE.json")

GRAPH_URI = "bolt://localhost:7688"
EXPECT_GUIDELINES = 135
KS = (1, 5, 10, 20, 50, 100)
DEEP = 200
ARMS = ("exact_offline", "live_ann", "native_hierarchy")
PRIMARY_ARM = "exact_offline"
SEED = 20260728                    # the analysis seed, fixed before scoring
N_BOOT = 10000


# --------------------------------------------------------------------------- query text
def enriched_query(v: dict, pax: dict, param: str) -> str:
    """The enriched query: the record's population axes plus the parameter."""
    dc = ", ".join(sorted(pax["disease_context"])) or "none established"
    flags = ", ".join(v.get("cm_flags") or []) or "none recorded"
    return (f"Patient: {v.get('age')} {v.get('sex')}. Risk tier: {pax['risk_tier']}. "
            f"Age band: {pax['age_band']}. Established conditions: {dc}. "
            f"Comorbidity flags: {flags}. For THIS patient's specific risk population, "
            f"what is the recommended {param} treatment target, and which population does "
            f"that target apply to?")


# --------------------------------------------------------------------------- graph
def driver(uri: str):
    from neo4j import GraphDatabase
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    drv = GraphDatabase.driver(uri, auth=auth)
    n = drv.execute_query("MATCH (g:Guideline) RETURN count(g) AS n").records[0]["n"]
    if n != EXPECT_GUIDELINES:
        drv.close()
        raise SystemExit(f"{uri} has {n} guidelines, expected {EXPECT_GUIDELINES}: not the pinned graph")
    return drv


def recommendation_hits(drv, qvec, k: int) -> list[dict]:
    records = drv.execute_query(
        "CALL db.index.vector.queryNodes('recommendation_embedding', $k, $qvec) "
        "YIELD node AS r, score "
        "RETURN r.id AS parent_id, score ORDER BY score DESC",
        k=k, qvec=qvec).records
    return [dict(row) for row in records]


def chunk_hits(drv, qvec, k: int) -> list[dict]:
    records = drv.execute_query(
        "CALL db.index.vector.queryNodes('chunk_embedding', $k, $qvec) "
        "YIELD node AS c, score "
        "MATCH (r:Recommendation)-[:HAS_CHUNK]->(c) "
        "RETURN c.id AS chunk_id, r.id AS parent_id, score ORDER BY score DESC",
        k=k, qvec=qvec).records
    return [dict(row) for row in records]


def merge_parent_hits(rec_hits: Iterable[dict], ch_hits: Iterable[dict], k: int) -> list[dict]:
    """Max-deduplicate the two streams by recommendation parent."""
    merged = {}
    for stream, rows in (("recommendation", rec_hits), ("chunk", ch_hits)):
        for row in rows:
            parent_id = row.get("parent_id")
            if parent_id is None:
                raise ValueError(f"{stream} hit has no recommendation parent: {row}")
            score = float(row["score"])
            cur = merged.setdefault(
                parent_id, {"parent_id": parent_id, "score": score, "sources": set(), "chunk_ids": set()})
            cur["score"] = max(cur["score"], score)
            cur["sources"].add(stream)
            if row.get("chunk_id") is not None:
                cur["chunk_ids"].add(row["chunk_id"])
    ranked = sorted(merged.values(), key=lambda row: (-row["score"], str(row["parent_id"])))[:k]
    return [{**row, "sources": sorted(row["sources"]), "chunk_ids": sorted(row["chunk_ids"], key=str)}
            for row in ranked]


def native_parent_hits(drv, qvec, k: int) -> tuple[list[dict], dict]:
    """A certified top-k after parent mapping and deduplication: the chunk budget doubles until
    the k-th merged score is at or above the last chunk score fetched."""
    recs = recommendation_hits(drv, qvec, k)
    if len(recs) != k:
        raise RuntimeError(f"recommendation index returned {len(recs)} hits for k={k}")
    chunk_budget = k
    while True:
        chunks = chunk_hits(drv, qvec, chunk_budget)
        merged = merge_parent_hits(recs, chunks, k)
        if len(merged) != k:
            raise RuntimeError(f"native hierarchy returned {len(merged)} parents for k={k}")
        kth_score = merged[-1]["score"]
        chunk_tail = float(chunks[-1]["score"]) if chunks else float("-inf")
        if len(chunks) < chunk_budget or kth_score >= chunk_tail:
            break
        chunk_budget *= 2
        if chunk_budget > 65536:
            raise RuntimeError("could not certify top-k after 65,536 chunk hits")
    audit = {
        "recommendation_hits": len(recs),
        "chunk_hits_queried": len(chunks),
        "unique_chunk_parents": len({row["parent_id"] for row in chunks}),
        "unique_parents_before_topk": len({row["parent_id"] for row in recs + chunks}),
        "matched_parent_budget": len(merged),
        "parents_from_recommendation_stream": sum("recommendation" in row["sources"] for row in merged),
        "parents_from_chunk_stream": sum("chunk" in row["sources"] for row in merged),
        "parents_from_both_streams": sum(len(row["sources"]) == 2 for row in merged),
        "certified_kth_score": round(kth_score, 8),
        "last_chunk_score": round(chunk_tail, 8) if chunks else None,
    }
    return merged, audit


# --------------------------------------------------------------------------- scoring
def best_rank(order: list, rid: str):
    """0-indexed rank of `rid` in `order`, or None when it is not retrieved within the depth."""
    for r, x in enumerate(order):
        if x == rid:
            return r
    return None


def cluster_boot(arrs: list, stat, rng) -> tuple[float, float]:
    """Two-level cluster bootstrap: resample components with replacement, then decisions within
    each. Percentile interval over N_BOOT draws; `stat` maps a stacked (n, k) sample to a scalar."""
    K = len(arrs)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        take = [arrs[j][rng.integers(0, len(arrs[j]), size=len(arrs[j]))]
                for j in rng.integers(0, K, size=K)]
        boot[i] = stat(np.vstack(take))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def agg(rows: list, key: str | None = None, val: str | None = None) -> dict:
    sel = [r for r in rows if key is None or r[key] == val]
    n = len(sel)
    out = {"n_decisions": n}
    if not n:
        return out
    for arm in ARMS:
        g = [r[arm]["gold"] for r in sel]
        f = [r[arm]["foil"] for r in sel]
        out[arm] = {
            "recall_at_k": {str(k): round(sum(1 for x in g if x is not None and x < k) / n, 4)
                            for k in KS},
            # strict bury: both retrieved and the foil out-ranks the target
            "bury_rate": round(sum(1 for x, y in zip(g, f)
                                   if x is not None and y is not None and y < x) / n, 4),
            # superset: the foil is retrieved and the target is either absent or below it
            "bury_or_target_absent": round(sum(1 for x, y in zip(g, f)
                                               if y is not None and (x is None or y < x)) / n, 4),
            "target_not_retrieved_at_depth": round(sum(1 for x in g if x is None) / n, 4),
            "neither_retrieved": round(sum(1 for x, y in zip(g, f)
                                           if x is None and y is None) / n, 4),
            "median_gold_rank_1indexed": (
                None if all(x is None for x in g)
                else int(np.median([x + 1 for x in g if x is not None]))),
        }
    return out


def clustered_recall(rows: list, pk2c: dict, arm: str, rng) -> dict:
    """Component-clustered percentile intervals on R@k for one arm."""
    out = {}
    for k in KS:
        g = defaultdict(list)
        for r in rows:
            hit = r[arm]["gold"] is not None and r[arm]["gold"] < k
            g[pk2c[r["pair_key"]]].append(1.0 if hit else 0.0)
        arrs = [np.asarray(v, dtype=float).reshape(-1, 1) for v in g.values()]
        point = float(np.vstack(arrs).mean())
        lo, hi = cluster_boot(arrs, lambda s: float(s[:, 0].mean()), rng)
        out[str(k)] = {"point": round(point, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                       "n_components": len(arrs)}
    return out


def _delta_stats(rows: list) -> dict:
    """Summarize target rank differences for decisions where both arms retrieve it."""
    d = [abs(r["live_ann"]["gold"] - r["exact_offline"]["gold"]) for r in rows
         if r["live_ann"]["gold"] is not None and r["exact_offline"]["gold"] is not None]
    presence = sum(1 for r in rows
                   if (r["live_ann"]["gold"] is None) != (r["exact_offline"]["gold"] is None))
    return {"n_both_retrieved": len(d), "presence_disagreements": presence,
            "mean": round(float(np.mean(d)), 3) if d else None,
            "median": int(np.median(d)) if d else None,
            "max": int(max(d)) if d else None,
            "n_over_5_places": sum(1 for x in d if x > 5)}


def clustered_bury(rows: list, pk2c: dict, arm: str, rng) -> dict:
    g = defaultdict(list)
    for r in rows:
        x, y = r[arm]["gold"], r[arm]["foil"]
        g[pk2c[r["pair_key"]]].append(1.0 if (x is not None and y is not None and y < x) else 0.0)
    arrs = [np.asarray(v, dtype=float).reshape(-1, 1) for v in g.values()]
    point = float(np.vstack(arrs).mean())
    lo, hi = cluster_boot(arrs, lambda s: float(s[:, 0].mean()), rng)
    return {"point": round(point, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "n_components": len(arrs)}


# --------------------------------------------------------------------------- inputs
def load(P: dict):
    """Every frozen input checked against the artefact that declared it; a mismatch is fatal."""
    ITEMS, CMAP = Path(P["items"]), Path(P["cmap"])
    FREEZE_J, FREEZE_V = Path(P["freeze"] + ".json"), Path(P["freeze"] + ".npy")
    cmap = json.loads(CMAP.read_text())
    items = [json.loads(l) for l in ITEMS.open() if l.strip()]

    got = hashlib.sha256(ITEMS.read_bytes()).hexdigest()
    if got != cmap["source_sha256"]:
        raise SystemExit(f"item file drifted from the component map: {got[:16]} vs "
                         f"{cmap['source_sha256'][:16]}; Dimension 1 would be scored on a different "
                         f"retention than Dimension 2")
    if len(items) != cmap["n_decisions"]:
        raise SystemExit(f"{len(items)} items but the map declares {cmap['n_decisions']} decisions")

    fz = json.loads(FREEZE_J.read_text())
    vecs = np.load(FREEZE_V)
    if hashlib.sha256(vecs.tobytes()).hexdigest()[:16] != fz["vectors_sha256_16"]:
        raise SystemExit(f"{FREEZE_V.name} does not match its declared hash")
    if fz["items_file"] != str(ITEMS) or fz["n_items"] != len(items):
        raise SystemExit(f"the frozen vectors were built for {fz['items_file']} "
                         f"(n={fz['n_items']}), not this item set")

    man = json.loads((IDX / "INDEX_MANIFEST.json").read_text())
    ids = json.loads((IDX / "leaf_ids.json").read_text())
    mat = np.load(IDX / "leaf_embeddings.npy")
    if hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] != man["leaf_ids_sha256_16"]:
        raise SystemExit("leaf_ids.json does not match INDEX_MANIFEST")
    if hashlib.sha256(mat.tobytes()).hexdigest()[:16] != man["embeddings_sha256_16"]:
        raise SystemExit("leaf_embeddings.npy does not match INDEX_MANIFEST")
    if man["graph_uri"] != GRAPH_URI or man["n_guidelines"] != EXPECT_GUIDELINES:
        raise SystemExit(f"the pinned index was built from {man['graph_uri']} "
                         f"({man['n_guidelines']} guidelines), not the pinned graph")
    if not (len(ids) == mat.shape[0] == man["n_indexed"]):
        raise SystemExit(f"index id/vector counts disagree: {len(ids)} ids, {mat.shape[0]} vectors, "
                         f"manifest says {man['n_indexed']}")
    norms = np.linalg.norm(mat, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise SystemExit(f"pinned vectors are not L2-normalised (min {norms.min():.6f}, "
                         f"max {norms.max():.6f}); a dot product is not a cosine")

    att = json.loads(ATTEST.read_text())
    if att.get("verdict") != "EQUIVALENT" or att.get("graph_uri") != GRAPH_URI:
        raise SystemExit(f"index equivalence is {att.get('verdict')} on {att.get('graph_uri')}; "
                         f"the index is not attested against the pinned checkpoint")

    indexed = set(ids)
    unembedded = set(man["ids_without_embedding"])
    gold_foil = {it["candA"]["rec_id"] for it in items} | {it["candB"]["rec_id"] for it in items}
    lost = sorted(gold_foil & unembedded)
    if lost:
        raise SystemExit(f"{len(lost)} gold/foil recommendation(s) carry no embedding and are "
                         f"unretrievable by construction, e.g. {lost[:3]}; recall would be a "
                         f"ceiling, not a result")
    missing = sorted(gold_foil - indexed)
    if missing:
        raise SystemExit(f"{len(missing)} gold/foil recommendation(s) are absent from the pinned "
                         f"index, e.g. {missing[:3]}")

    pk2c = {pk: c["component_id"] for c in cmap["components"] for pk in c["ordered_pair_keys"]}
    unmapped = {it["pair_key"] for it in items if it["pair_key"] not in pk2c}
    if unmapped:
        raise SystemExit(f"{len(unmapped)} pair_key(s) absent from the component map")
    return items, cmap, pk2c, fz, vecs, ids, mat, man, att


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort", choices=sorted(COHORTS))
    ap.add_argument("--uri", default=os.environ.get("NEO4J_URI", GRAPH_URI))
    args = ap.parse_args()
    P = COHORTS[args.cohort]
    OUT = Path(P["out"])

    items, cmap, pk2c, fz, vecs, ids, mat, man, att = load(P)
    tindex = fz["text_index"]
    pos_of = {rid: i for i, rid in enumerate(ids)}
    print(f"loaded {len(items)} decisions | index {mat.shape} | freeze {vecs.shape}", flush=True)

    drv = driver(args.uri)
    try:
        gf = sorted({it["candA"]["rec_id"] for it in items} | {it["candB"]["rec_id"] for it in items})
        cov = [dict(r) for r in drv.execute_query(
            "MATCH (r:Recommendation) WHERE r.id IN $ids "
            "OPTIONAL MATCH (r)-[:HAS_CHUNK]->(c:Chunk) "
            "RETURN r.id AS id, count(c) AS n_chunks, r.node_kind AS kind", ids=gf).records]
        corpus = dict(drv.execute_query(
            "MATCH (r:Recommendation) "
            "WITH count(r) AS n_recommendations, "
            "     count(CASE WHEN r.embedding IS NOT NULL THEN 1 END) AS n_embedded, "
            "     count(CASE WHEN r.embedding IS NOT NULL AND NOT (r)-[:HAS_CHUNK]->() THEN 1 END) "
            "         AS n_embedded_chunkless "
            "MATCH (c:Chunk) "
            "RETURN n_recommendations, n_embedded, n_embedded_chunkless, count(c) AS n_chunks, "
            "       count(CASE WHEN c.embedding IS NOT NULL THEN 1 END) AS n_embedded_chunks"
        ).records[0])
        corpus["n_chunks_without_a_recommendation_parent"] = drv.execute_query(
            "MATCH (c:Chunk) WHERE NOT (:Recommendation)-[:HAS_CHUNK]->(c) RETURN count(c) AS n"
        ).records[0]["n"]
        drv_chunk_share = [dict(r) for r in drv.execute_query(
            "MATCH (r:Recommendation) WHERE r.embedding IS NOT NULL "
            "RETURN r.node_kind AS k, count(*) AS n, "
            "       sum(CASE WHEN (r)-[:HAS_CHUNK]->() THEN 1 ELSE 0 END) AS wc").records]

        rows, audits = [], []
        for i, it in enumerate(items, 1):
            pax = b.patient_axes(it["patient"])
            qtext = enriched_query(it["patient"], pax, it["param"])
            if qtext not in tindex:
                raise SystemExit(f"query for {it['patient']['patient_id']}|{it['param']} is not in "
                                 f"the frozen text index; it would need a fresh embedding call")
            qv = vecs[tindex[qtext]].astype(np.float32)
            qn = qv / (np.linalg.norm(qv) + 1e-8)

            scores = mat @ qn
            order_exact = [ids[p] for p in np.argsort(-scores)[:DEEP]]
            order_live = [r["parent_id"] for r in recommendation_hits(drv, qv.tolist(), DEEP)]
            nat, audit = native_parent_hits(drv, qv.tolist(), DEEP)
            order_nat = [r["parent_id"] for r in nat]
            audits.append(audit)
            if len(order_live) != DEEP or len(set(order_nat)) != DEEP:
                raise SystemExit(f"arm depth is not {DEEP} unique parents on item {i}")

            gold, foil = it["candA"]["rec_id"], it["candB"]["rec_id"]
            row = {"patient_id": it["patient"]["patient_id"], "param": it["param"],
                   "substrate": it["substrate"], "pair_key": it["pair_key"],
                   "component_id": pk2c[it["pair_key"]],
                   "exact_gold_score": round(float(scores[pos_of[gold]]), 6),
                   "exact_foil_score": round(float(scores[pos_of[foil]]), 6)}
            row["exact_margin"] = round(row["exact_gold_score"] - row["exact_foil_score"], 6)
            for arm, order in (("exact_offline", order_exact), ("live_ann", order_live),
                               ("native_hierarchy", order_nat)):
                row[arm] = {"gold": best_rank(order, gold), "foil": best_rank(order, foil)}
            row["ann_agreement"] = {
                "top10_overlap": len(set(order_exact[:10]) & set(order_live[:10])),
                "top100_overlap": len(set(order_exact[:100]) & set(order_live[:100])),
                "gold_rank_equal": row["exact_offline"]["gold"] == row["live_ann"]["gold"],
            }
            rows.append(row)
            if i % 20 == 0:
                print(f"  evaluated {i}/{len(items)}", flush=True)
    finally:
        drv.close()

    tol = fz["encoder_tolerance"]
    fragile = [r for r in rows if abs(r["exact_margin"]) < tol]

    result = {
        "generated_by": "availability.py",
        "generated_on": str(date.today()),
        "cohort": args.cohort,
        "contains_patient_identifiers": True,
        "local_only": "patient ids are pseudonymous EHR keys; this file is never published, only "
                      "the markdown summary and the aggregate numbers are",
        "task": "Dimension 1: retrieval availability of the applicable target",
        "question": "before applicability can be judged, is the panel-validated applicable "
                    "recommendation even retrievable, and does the same-value foil out-rank it?",
        "corpus": {"graph_uri": args.uri, "n_guidelines": EXPECT_GUIDELINES, **corpus},
        "benchmark": {
            "items_file": P["items"], "items_sha256": cmap["source_sha256"],
            "n_decisions": cmap["n_decisions"],
            "n_directional_contrasts": cmap["n_directional_contrasts"],
            "n_unordered_pairs": cmap["n_unordered_pairs"],
            "n_components": cmap["n_components"],
            "n_distinct_recommendations": cmap["n_recommendations"],
            "n_distinct_targets": len({it["candA"]["rec_id"] for it in items}),
            "n_distinct_foils": len({it["candB"]["rec_id"] for it in items}),
            "gold": "candA, the panel-validated APPLIES target",
            "foil": "candB, the same-value, different-population candidate",
            "reported_as": (f"{cmap['n_decisions']} decisions over "
                            f"{cmap['n_directional_contrasts']} directional contrasts nested within "
                            f"{cmap['n_unordered_pairs']} unordered pairs within "
                            f"{cmap['n_components']} components"),
        },
        "index": {
            "path": str(IDX), "n_indexed": man["n_indexed"],
            "n_without_embedding": man["n_without_embedding"],
            "leaf_ids_sha256_16": man["leaf_ids_sha256_16"],
            "embeddings_sha256_16": man["embeddings_sha256_16"],
            "recall_ceiling_check": "PASS: no gold or foil recommendation is unembedded",
        },
        "queries": {
            "n": len(items),
            "all_distinct": len({r["patient_id"] + r["param"] for r in rows}) == len(rows),
            "construction": "enriched patient+parameter (availability.enriched_query)",
            "vectors": P["freeze"] + ".npy", "vectors_sha256_16": fz["vectors_sha256_16"],
            "source": "the Dimension-2 comparator freeze; no embedding call was made",
            "embed_model": fz["embed_model"], "gateway": fz["gateway"],
            "provider_pinned": fz["provider_pinned"],
            "served_model_attested": fz["served_model_attested"],
            "byte_identical_to_dim2_comparator": True,
        },
        "encoder_attestation": {
            "artefact": str(ATTEST), "verdict": att["verdict"],
            "graph_uri": att["graph_uri"], "sample_size": att["sample_size"],
            "identity_tolerance": att["identity_tolerance"],
            "max_absolute_deviation_from_identity": att.get("max_absolute_deviation_from_identity"),
            "scope": "a node sample of the pinned graph, re-attested rather than re-embedded; "
                     "not a per-node re-verification of all indexed vectors",
        },
        "arms": {
            "exact_offline": "exhaustive cosine over the pinned recommendation matrix: "
                             "deterministic, exactly reproducible, PRIMARY",
            "live_ann": "live Neo4j recommendation_embedding vector index: approximate nearest "
                        "neighbour, so it need not equal exhaustive cosine",
            "native_hierarchy": "recommendation stream UNION support-chunk hits mapped to their "
                                ":Recommendation parent via HAS_CHUNK, merged by max score",
        },
        "primary_arm": PRIMARY_ARM,
        "retrieval_depth": DEEP,
        "pooled": agg(rows),
        "by_cohort": {c: agg(rows, "substrate", c) for c in sorted({r["substrate"] for r in rows})},
        "clustered": {
            "unit": "connected component over shared recommendations",
            "seed": SEED, "B": N_BOOT,
            "recall_at_k": {a: clustered_recall(rows, pk2c, a, np.random.default_rng(SEED))
                            for a in ARMS},
            "bury_rate": {a: clustered_bury(rows, pk2c, a, np.random.default_rng(SEED))
                          for a in ARMS},
        },
        "by_component": {
            str(c): {"n": sum(1 for r in rows if r["component_id"] == c),
                     **{a: {"r_at_5": round(sum(1 for r in rows if r["component_id"] == c
                                                and r[a]["gold"] is not None and r[a]["gold"] < 5)
                                            / max(1, sum(1 for r in rows if r["component_id"] == c)), 4),
                           "bury": round(sum(1 for r in rows if r["component_id"] == c
                                             and r[a]["gold"] is not None and r[a]["foil"] is not None
                                             and r[a]["foil"] < r[a]["gold"])
                                         / max(1, sum(1 for r in rows if r["component_id"] == c)), 4)}
                        for a in ARMS}}
            for c in sorted({r["component_id"] for r in rows})
        },
        "ann_agreement_audit": {
            "why": "live_ann is approximate; if it disagrees with exhaustive cosine, a difference "
                   "between the two arms is an index artefact and not a corpus property",
            "gold_rank_identical": sum(1 for r in rows if r["ann_agreement"]["gold_rank_equal"]),
            "of": len(rows),
            "mean_top10_overlap": round(float(np.mean([r["ann_agreement"]["top10_overlap"]
                                                       for r in rows])), 3),
            "mean_top100_overlap": round(float(np.mean([r["ann_agreement"]["top100_overlap"]
                                                        for r in rows])), 3),
            "gold_rank_abs_delta": _delta_stats(rows),
        },
        "support_chunk_coverage": {
            "why": "the native hierarchy can only add a parent that has support chunks to add",
            "gold_and_foil_recommendations": len(cov),
            "with_at_least_one_support_chunk": sum(1 for c in cov if c["n_chunks"] > 0),
            "chunkless": sum(1 for c in cov if c["n_chunks"] == 0),
            "by_node_kind": {k: {"n": sum(1 for c in cov if c["kind"] == k),
                                 "with_chunks": sum(1 for c in cov if c["kind"] == k
                                                    and c["n_chunks"] > 0)}
                             for k in sorted({c["kind"] for c in cov})},
            "corpus_wide_share_with_chunks": {
                r["k"]: {"n": r["n"], "with_chunks": r["wc"], "share": round(r["wc"] / r["n"], 4)}
                for r in (dict(x) for x in drv_chunk_share)},
            "corpus_chunks_without_a_recommendation_parent":
                corpus["n_chunks_without_a_recommendation_parent"],
        },
        "fragility": {
            "encoder_tolerance": tol,
            "why": "the gold-vs-foil cosine margin decides the bury outcome; a margin below the "
                   "encoder's attested reproducibility bound is not a stable decision",
            "n_bury_decisions_below_tolerance": len(fragile),
            "share": round(len(fragile) / len(rows), 4),
            "items": [{"patient_id": r["patient_id"], "param": r["param"],
                       "margin": r["exact_margin"]} for r in fragile],
        },
        "mapping_audit": {
            "all_items_reached_the_parent_budget": all(a["matched_parent_budget"] == DEEP
                                                       for a in audits),
            "max_chunk_hits_queried": max(a["chunk_hits_queried"] for a in audits),
            "mean_parents_from_chunk_stream": round(
                float(np.mean([a["parents_from_chunk_stream"] for a in audits])), 2),
            "mean_parents_from_both_streams": round(
                float(np.mean([a["parents_from_both_streams"] for a in audits])), 2),
        },
        "per_decision": rows,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "AVAILABILITY_RESULT_M3.json").write_text(json.dumps(result, indent=1))
    (OUT / "AVAILABILITY_RESULT_M3.md").write_text(markdown(result))
    print(f"\nwrote {OUT/'AVAILABILITY_RESULT_M3.json'} + .md")
    summary(result)


def markdown(r: dict) -> str:
    p, cl, bch = r["pooled"], r["clustered"], r["by_cohort"]
    prim = p[PRIMARY_ARM]
    nd = r["benchmark"]["n_decisions"]
    L = [f"# Dimension 1: retrieval availability ({r['cohort']})", "",
         f"Computed {r['generated_on']} by `availability.py`. Full numbers in "
         f"`AVAILABILITY_RESULT_M3.json` (local only: it carries patient identifiers).", "",
         "```",
         r["benchmark"]["reported_as"],
         f"corpus  {r['corpus']['n_guidelines']} guidelines, "
         f"{r['corpus']['n_recommendations']:,} recommendations "
         f"({r['corpus']['n_embedded']:,} embedded), {r['corpus']['n_chunks']:,} support chunks",
         f"index   {r['index']['path']}  {r['index']['n_indexed']:,} vectors  "
         f"sha {r['index']['embeddings_sha256_16']}",
         f"depth   {r['retrieval_depth']}    primary arm  {PRIMARY_ARM}",
         "```", "",
         f"**No embedding call was made.** All {nd} enriched queries were already frozen for the "
         "Dimension-2 comparator (sha "
         f"`{r['queries']['vectors_sha256_16']}`), so availability and applicability are computed from "
         "byte-identical query vectors.", "",
         "## 1. Recall by depth", "",
         "| arm | " + " | ".join(f"R@{k}" for k in KS) + " | bury | target not found |",
         "|---|" + "---:|" * (len(KS) + 2)]
    for a in ARMS:
        rk = p[a]["recall_at_k"]
        L.append(f"| `{a}` | " + " | ".join(f"{rk[str(k)]*100:.1f}" for k in KS)
                 + f" | {p[a]['bury_rate']*100:.1f} | "
                 f"{p[a]['target_not_retrieved_at_depth']*100:.1f} |")
    c5, c20 = cl["recall_at_k"][PRIMARY_ARM]["5"], cl["recall_at_k"][PRIMARY_ARM]["20"]
    bq = cl["bury_rate"][PRIMARY_ARM]
    L += ["", "All percentages. Component-clustered 95% intervals on the primary arm "
          f"(seed {cl['seed']}, B={cl['B']:,}, K={c5['n_components']} components): "
          f"R@5 {c5['point']*100:.1f}% [{c5['ci_lo']*100:.1f}, {c5['ci_hi']*100:.1f}], "
          f"R@20 {c20['point']*100:.1f}% [{c20['ci_lo']*100:.1f}, {c20['ci_hi']*100:.1f}], "
          f"bury {bq['point']*100:.1f}% [{bq['ci_lo']*100:.1f}, {bq['ci_hi']*100:.1f}]. "
          f"{nd} decisions share only {r['benchmark']['n_distinct_targets']} distinct target "
          "recommendations, so the component is the denominator for an interval.", "",
          f"The target sits at a median rank of {prim['median_gold_rank_1indexed']}; recall climbs "
          f"{prim['recall_at_k']['1']*100:.1f} -> {prim['recall_at_k']['10']*100:.1f} -> "
          f"{prim['recall_at_k']['20']*100:.1f} -> {prim['recall_at_k']['100']*100:.1f}% across "
          f"k=1/10/20/100, and {prim['target_not_retrieved_at_depth']*100:.1f}% of targets are never "
          f"retrieved within depth {r['retrieval_depth']}.", "",
          "## 2. By substrate", "",
          "| substrate | n | R@5 | R@20 | R@100 | bury | bury or target absent | median target rank |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c, v in bch.items():
        e = v[PRIMARY_ARM]
        L.append(f"| {c} | {v['n_decisions']} | {e['recall_at_k']['5']*100:.1f} | "
                 f"{e['recall_at_k']['20']*100:.1f} | {e['recall_at_k']['100']*100:.1f} | "
                 f"{e['bury_rate']*100:.1f} | {e['bury_or_target_absent']*100:.1f} | "
                 f"{e['median_gold_rank_1indexed']} |")
    L += ["", "`bury` requires both retrieved and the foil ranked higher (the strict definition); "
          "`bury or target absent` is the superset.", "",
          "## 3. Where the burying happens", "",
          "| component | n | R@5 | bury |", "|---|---:|---:|---:|"]
    for c, v in r["by_component"].items():
        L.append(f"| {c} | {v['n']} | {v[PRIMARY_ARM]['r_at_5']*100:.1f} | "
                 f"{v[PRIMARY_ARM]['bury']*100:.1f} |")
    bury_by = {c: v[PRIMARY_ARM]["bury"] for c, v in r["by_component"].items()}
    top = max(bury_by, key=bury_by.get) if bury_by else None
    nz = [c for c, x in bury_by.items() if x > 0]
    if top is not None and bury_by[top] > 0:
        L += ["", f"Bury concentrates in **{top}** ({bury_by[top]*100:.1f}%)"
              + (f", with {', '.join(c for c in nz if c != top)} the other non-zero component(s)."
                 if len(nz) > 1 else " (the only non-zero component).")]
    else:
        L += ["", "The foil never out-ranks the target under `exact_offline` on this retention."]
    L += ["", "## 4. Audits", "",
          f"- **Recall ceiling.** {r['index']['n_without_embedding']} of "
          f"{r['corpus']['n_recommendations']:,} recommendations carry no embedding; the script "
          f"aborts if any gold/foil target is among them: {r['index']['recall_ceiling_check']}.",
          f"- **Approximate vs exhaustive.** live_ann agrees on the target's exact rank in "
          f"{r['ann_agreement_audit']['gold_rank_identical']}/{r['ann_agreement_audit']['of']} "
          f"decisions; mean |delta rank| {r['ann_agreement_audit']['gold_rank_abs_delta']['mean']} places "
          f"(max {r['ann_agreement_audit']['gold_rank_abs_delta']['max']}), "
          f"{r['ann_agreement_audit']['gold_rank_abs_delta']['presence_disagreements']} presence "
          f"disagreements, mean top-100 overlap {r['ann_agreement_audit']['mean_top100_overlap']:.1f}"
          "/100.",
          f"- **Encoder.** Re-attested, not re-embedded: `{r['encoder_attestation']['artefact']}` is "
          f"`{r['encoder_attestation']['verdict']}` ({r['encoder_attestation']['sample_size']}-node "
          f"sample, tolerance {r['encoder_attestation']['identity_tolerance']}).",
          f"- **Fragility.** {r['fragility']['n_bury_decisions_below_tolerance']} of "
          f"{r['benchmark']['n_decisions']} bury decisions turn on a gold-vs-foil cosine margin below "
          f"the encoder's attested {r['fragility']['encoder_tolerance']} bound.",
          f"- **Orphan chunks.** "
          f"{r['support_chunk_coverage']['corpus_chunks_without_a_recommendation_parent']:,} of "
          f"{r['corpus']['n_chunks']:,} chunks have no `:Recommendation` parent.", ""]
    return "\n".join(L)


def summary(res: dict) -> None:
    p = res["pooled"]
    print(f"\n=== Dimension 1 availability, {res['cohort']} ({res['benchmark']['reported_as']}) ===")
    hdr = "  arm                 " + "".join(f"  R@{k:<4}" for k in KS) + "   bury   miss"
    print(hdr)
    for a in ARMS:
        r = p[a]["recall_at_k"]
        print(f"  {a:<20}" + "".join(f"  {r[str(k)]*100:5.1f}" for k in KS)
              + f"  {p[a]['bury_rate']*100:5.1f}  {p[a]['target_not_retrieved_at_depth']*100:5.1f}")
    c = res["clustered"]["recall_at_k"][PRIMARY_ARM]["5"]
    bq = res["clustered"]["bury_rate"][PRIMARY_ARM]
    print(f"\n  {PRIMARY_ARM} R@5  {c['point']*100:.1f}% [{c['ci_lo']*100:.1f}, {c['ci_hi']*100:.1f}]"
          f"   bury {bq['point']*100:.1f}% [{bq['ci_lo']*100:.1f}, {bq['ci_hi']*100:.1f}]"
          f"  (K={c['n_components']} components)")
    aa = res["ann_agreement_audit"]
    print(f"  live_ann agrees with exhaustive cosine on the gold rank in "
          f"{aa['gold_rank_identical']}/{aa['of']} decisions; mean top-100 overlap "
          f"{aa['mean_top100_overlap']:.1f}/100")
    sc = res["support_chunk_coverage"]
    print(f"  support chunks: {sc['with_at_least_one_support_chunk']}/"
          f"{sc['gold_and_foil_recommendations']} gold+foil recommendations carry any")


if __name__ == "__main__":
    main()
