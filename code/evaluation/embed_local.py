#!/usr/bin/env python3
"""Build the study's dense vectors locally with Qwen3-Embedding-8B.

Use SHA-256-pinned weights. Normalize whitespace and embed the raw text
without an instruction prefix, using the checkpoint's last-token pooling
and L2 normalization for both queries and recommendations.

The script writes the model hashes, query-vector cache, recommendation
vectors, and item embeddings for MIMIC-IV, NHANES, and eICU. It reads the
candidate vignettes, guideline-graph recommendations, and stage-5 items.

    python embed_local.py pin        # sha256 weights pin
    python embed_local.py queries    # MIMIC-IV vignette query-vector cache
    python embed_local.py corpus     # recommendation side-car vectors
    python embed_local.py stage5     # MIMIC-IV item-side freeze
    python embed_local.py external   # NHANES + eICU item-side freezes
    python embed_local.py all        # pin + queries + corpus
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

import build_pop_items as b
import pop_applicability_eval as pae
import pop_vector_baselines as V

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
load_dotenv(".env")

PROTOCOL = "ml4h_2026_bedrock/m3"
# local weights directory; set QWEN3_EMBED_WEIGHTS to point at the checkpoint
WEIGHTS = Path(os.environ.get("QWEN3_EMBED_WEIGHTS", "models/Qwen3-Embedding-8B"))
OUT = ROOT / "reports/m3/embed_local"
PIN = OUT / "WEIGHTS_PIN.json"
Q_MIMIC = OUT / "query_embed_cache_mimic_local.json"
CORPUS_NPZ = OUT / "corpus_recs_local.npz"
CORPUS_MAN = OUT / "corpus_recs_local.json"
GRAPH_URI = "bolt://localhost:7688"
BATCH = 2
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/mimic/benchmark/action_candidates.json                       MIMIC-IV vignettes
#   reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl MIMIC-IV stage-5 items
#   reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl NHANES stage-5 items
#   reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl     eICU stage-5 items
CAND_MIMIC = ROOT / "reports/mimic/benchmark/action_candidates.json"
STAGE5_MIMIC = ROOT / "reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl"
EXTERNAL_JOBS = {
    "nhanes": (ROOT / "reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl",
               ROOT / "reports/m3/nhanes/EMBED_FREEZE_NHANES_M3E"),
    "eicu": (ROOT / "reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl",
             ROOT / "reports/m3/eicu/EMBED_FREEZE_EICU_M3E"),
}

# The reproducibility bound this encoder is attested to by the index-equivalence check:
# 120/120 stored vectors reproduced at max |1-cos| = 0.0037.
ENCODER_TOLERANCE = 0.0037


def norm_ws(s) -> str:
    return " ".join(str(s or "").split())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_pin() -> dict:
    files = sorted(p for p in WEIGHTS.rglob("*") if p.is_file())
    pins = {str(p.relative_to(WEIGHTS)): sha256_file(p) for p in files}
    doc = {"protocol": PROTOCOL, "encoder": "Qwen3-Embedding-8B (local)",
           "weights_dir": str(WEIGHTS), "n_files": len(pins), "sha256": pins,
           "convention": "raw norm_ws text, no instruction prefix, checkpoint last-token pooling + L2 norm",
           "pinned_on": str(date.today())}
    OUT.mkdir(parents=True, exist_ok=True)
    PIN.write_text(json.dumps(doc, indent=1))
    print(f"pinned {len(pins)} weight files -> {PIN.relative_to(ROOT)}")
    return doc


_model = None


def model():
    global _model
    if _model is None:
        import torch
        from sentence_transformers import SentenceTransformer
        if not PIN.exists():
            raise SystemExit("REFUSING to embed: run `pin` first (weights must be sha256-pinned at freeze)")
        _model = SentenceTransformer(str(WEIGHTS), device="cuda",
                                     model_kwargs={"torch_dtype": torch.float16})
        _model.max_seq_length = 2048
    return _model


def embed(texts: list[str]) -> np.ndarray:
    m = model()
    v = m.encode(texts, batch_size=BATCH, normalize_embeddings=True,
                 show_progress_bar=True, convert_to_numpy=True)
    return v.astype(np.float32)


def texts_for(items: list[dict]) -> tuple[list[str], dict]:
    """Exactly what the two cosine arms embed, and the per-item query for each arm."""
    cands = sorted({c["text"] for it in items for c in (it["candA"], it["candB"])})
    qn = {id(it): pae.patient_query(it["patient"], it["param"]) for it in items}
    qe = {id(it): V.enriched_query(it["patient"], it["pax"], it["param"]) for it in items}
    allt = sorted(set(cands) | set(qn.values()) | set(qe.values()))
    return allt, {"naive": qn, "enriched": qe}


def arm(items: list[dict], emb: dict, q: dict) -> dict:
    """Score one cosine arm from frozen vectors using the stage-5 sa >= sb tie-break.

    Report the margin distribution alongside accuracy. Margins below the
    encoder's reproducibility bound indicate decisions sensitive to small
    changes in the vectors.
    """
    rows, margins = [], []
    for it in items:
        qv = emb[q[id(it)]]
        sa = float(emb[it["candA"]["text"]] @ qv)
        sb = float(emb[it["candB"]["text"]] @ qv)
        rows.append(sa >= sb)                           # candA is the target by construction
        margins.append(sa - sb)
    m = np.abs(np.asarray(margins))
    fragile = int((m < ENCODER_TOLERANCE).sum())
    return {
        "n": len(rows), "pairwise_accuracy": round(sum(rows) / len(rows), 4),
        "decision_margin": {
            "median_abs": round(float(np.median(m)), 5),
            "p10_abs": round(float(np.percentile(m, 10)), 5),
            "min_abs": round(float(m.min()), 6),
            "below_encoder_tolerance": fragile,
            "share_below_tolerance": round(fragile / len(rows), 4),
            "accuracy_if_fragile_dropped": round(
                sum(r for r, x in zip(rows, m) if x >= ENCODER_TOLERANCE)
                / max(1, int((m >= ENCODER_TOLERANCE).sum())), 4),
            "swing_if_all_fragile_flipped": round(fragile / len(rows), 4)},
    }


def _load_items(items_p: Path) -> list[dict]:
    items = [json.loads(l) for l in items_p.open() if l.strip()]
    for it in items:
        it["pax"] = b.patient_axes(it["patient"])       # deterministic; sets, not JSON lists
    return items


def cmd_queries() -> None:
    cases = json.loads(CAND_MIMIC.read_text())["cases"]
    vs = sorted({norm_ws(c["vignette"]) for c in cases})
    print(f"embedding {len(vs)} distinct MIMIC-IV vignettes locally ...", flush=True)
    emb = embed(vs)
    Q_MIMIC.write_text(json.dumps({t: [float(x) for x in e] for t, e in zip(vs, emb)}))
    print(f"wrote {Q_MIMIC.relative_to(ROOT)} ({len(vs)} vectors, dim {emb.shape[1]})")


def cmd_corpus() -> None:
    """Side-car vectors for every :Recommendation node: the dense retrieval arms read these."""
    from neo4j import GraphDatabase
    auth = (os.environ.get("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"])
    drv = GraphDatabase.driver(GRAPH_URI, auth=auth)
    try:
        n = drv.execute_query("MATCH (g:Guideline) RETURN count(g) AS n").records[0]["n"]
        assert n == 135, f"graph has {n} guidelines, expected 135"
        rows = drv.execute_query(
            "MATCH (r:Recommendation) WHERE r.id IS NOT NULL AND r.text IS NOT NULL "
            "RETURN r.id AS id, r.text AS text").records
    finally:
        drv.close()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate rec ids from graph"
    texts = [norm_ws(r["text"]) for r in rows]
    print(f"embedding {len(ids)} recommendation texts locally ...", flush=True)
    vecs = embed(texts)
    np.savez_compressed(CORPUS_NPZ, ids=np.array(ids), vecs=vecs)
    CORPUS_MAN.write_text(json.dumps({
        "protocol": PROTOCOL, "encoder": "Qwen3-Embedding-8B (local)",
        "weights_pin": str(PIN.relative_to(ROOT)), "graph_uri": GRAPH_URI,
        "n_guidelines": 135, "n_recs": len(ids), "dim": int(vecs.shape[1]),
        "text_definition": "norm_ws(r.text) per Recommendation node",
        "note": "side-car corpus vectors; the retrieval arms read these, never r.embedding",
        "generated_on": str(date.today())}, indent=1))
    print(f"wrote {CORPUS_NPZ.relative_to(ROOT)} + manifest ({len(ids)} recs, dim {vecs.shape[1]})")


def cmd_stage5() -> None:
    """The MIMIC-IV item-side embedding freeze, computed locally.

    Artifact schema: text_index / vectors_sha256_16 / dim / embed_model, the keys every stage-6
    consumer reads, with the same text-set definition and `sa >= sb` cosine scoring as texts_for and
    arm above. Items = the resolvable block written by the stage-5 item builder."""
    if not STAGE5_MIMIC.exists():
        raise SystemExit(f"{STAGE5_MIMIC} missing: build the stage-5 items first")
    items = _load_items(STAGE5_MIMIC)
    allt, q = texts_for(items)
    print(f"stage5: {len(items)} items, {len(allt)} distinct texts, embedding locally ...", flush=True)

    text_list = sorted(allt)
    vecs = embed(text_list)
    emb = {t: v for t, v in zip(text_list, vecs)}
    matrix = np.stack([emb[t] for t in text_list])

    out_v = ROOT / "reports/m3/mimic/EMBED_FREEZE_M3E.npy"
    out_j = ROOT / "reports/m3/mimic/EMBED_FREEZE_M3E.json"
    np.save(out_v, matrix)
    arms = {"cosine_naive": arm(items, emb, q["naive"]),
            "cosine_enriched": arm(items, emb, q["enriched"])}
    out_j.write_text(json.dumps({
        "schema": "embed_freeze_m3_v1", "protocol": PROTOCOL,
        "embed_model": "Qwen3-Embedding-8B (local)", "weights_pin": str(PIN.relative_to(ROOT)),
        "dim": int(matrix.shape[1]), "max_seq_length": 2048, "local_only": True,
        "convention": "raw text as produced by texts_for, no instruction prefix, "
                      "checkpoint last-token pooling + L2 norm",
        "items_file": str(STAGE5_MIMIC.relative_to(ROOT)),
        "items_sha256_16": hashlib.sha256(STAGE5_MIMIC.read_bytes()).hexdigest()[:16],
        "n_items": len(items),
        "text_index": {t: i for i, t in enumerate(text_list)},
        "vectors_sha256_16": hashlib.sha256(matrix.tobytes()).hexdigest()[:16],
        "cosine_arms": arms,
        "encoder_tolerance": ENCODER_TOLERANCE,
        "consistency_rule": "query and candidate vectors come from this SAME local encoder pass",
        "generated_on": str(date.today())}, indent=1))
    print(f"froze {out_v.relative_to(ROOT)} {matrix.shape} + manifest")
    for name, a_ in arms.items():
        print(f"  {name}: pairwise_accuracy {a_['pairwise_accuracy']} (n={a_['n']})")


def cmd_external() -> None:
    """The NHANES and eICU item-side embedding freezes, same convention and schema as cmd_stage5."""
    for cohort, (items_p, out_base) in EXTERNAL_JOBS.items():
        items = _load_items(items_p)
        allt, q = texts_for(items)
        text_list = sorted(allt)
        print(f"[{cohort}] {len(items)} items, {len(text_list)} distinct texts, embedding locally ...",
              flush=True)
        vecs = embed(text_list)
        emb = {t: v for t, v in zip(text_list, vecs)}
        matrix = np.stack([emb[t] for t in text_list])
        np.save(f"{out_base}.npy", matrix)
        arms = {"cosine_naive": arm(items, emb, q["naive"]),
                "cosine_enriched": arm(items, emb, q["enriched"])}
        Path(f"{out_base}.json").write_text(json.dumps({
            "schema": "embed_freeze_m3_v1", "protocol": "ml4h_2026_bedrock/m3e",
            "embed_model": "Qwen3-Embedding-8B (local)",
            "weights_pin": str(PIN.relative_to(ROOT)),
            "dim": int(matrix.shape[1]), "max_seq_length": 2048, "local_only": True,
            "convention": "raw text as produced by texts_for, no instruction prefix, "
                          "checkpoint last-token pooling + L2 norm",
            "items_file": str(items_p.relative_to(ROOT)),
            "items_sha256_16": hashlib.sha256(items_p.read_bytes()).hexdigest()[:16],
            "n_items": len(items), "n_texts": len(text_list),
            "text_index": {t: i for i, t in enumerate(text_list)},
            "vectors_sha256_16": hashlib.sha256(matrix.tobytes()).hexdigest()[:16],
            "cosine_arms": arms,
            "encoder_tolerance": ENCODER_TOLERANCE,
            "gateway": "local (Qwen3-Embedding-8B in-process; zero egress, no gateway exists)",
            "provider_pinned": "local weights sha256 (reports/m3/embed_local/WEIGHTS_PIN.json)",
            "served_model_attested": "not-applicable (local in-process encoder; the weights pin is "
                                     "the attestation)",
            "consistency_rule": "query and candidate vectors come from this SAME local encoder pass",
            "generated_on": str(date.today())}, indent=1))
        for name, a_ in arms.items():
            print(f"  [{cohort}] {name}: pairwise_accuracy {a_['pairwise_accuracy']} (n={a_['n']})")
        print(f"  froze {out_base}.npy {matrix.shape} + manifest")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "pin":
        cmd_pin()
    elif cmd == "queries":
        cmd_queries()
    elif cmd == "corpus":
        cmd_corpus()
    elif cmd == "stage5":
        cmd_stage5()
    elif cmd == "external":
        cmd_external()
    elif cmd == "all":
        cmd_pin()
        cmd_queries()
        cmd_corpus()
    else:
        raise SystemExit(f"unknown subcommand {cmd!r}")
