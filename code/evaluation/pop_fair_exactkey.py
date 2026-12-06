#!/usr/bin/env python3
"""Compare graph traversal and a flat exact-key index for D3 retrieval.

dump_table flattens (:Recommendation)-[:ASSERTS_ACTION]->(:ActionAtValue)
into rows. hash_index groups them by parameter and hash_units applies
the same crossing rule as the graph arm. The graph and hash arms should
return the same set.

The script compares the four methods at retrieval time, before the reader runs.

* graph traverses the graph and applies the action-aware crossing rule.
* hash_index uses the flat table and the same crossing rule.
* vec_meta ranks the exact-key candidates by cosine and keeps k.
* dense_only retrieves the top k by cosine over recommendation embeddings.

    python pop_fair_exactkey.py [--k 20] [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

import graph_retrieval as gr
import action_reader as C          # the crossing logic: to_patient_unit, applies, graph_units

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/mimic/benchmark/action_reference.json     action reference, per case
#   reports/mimic/benchmark/action_candidates.json    candidate cases and their vignettes
#   reports/mimic/benchmark/query_embed_cache.json    vignette query vectors
GOLD_F = Path("reports/mimic/benchmark/action_reference.json")
CAND_F = Path("reports/mimic/benchmark/action_candidates.json")
EMB_F = Path("reports/mimic/benchmark/query_embed_cache.json")
TABLE_F = Path("reports/corpus/action_at_value_table.json")
OUT = Path("reports/m3/mimic/exactkey_topology_check.json")


def dump_table(drv) -> list[dict]:
    """Flatten the graph join into the same rows graph_units() traverses.

    Use rid, the recommendation ID, as the foreign key for the link.
    """
    rows = drv.execute_query(
        "MATCH (r:Recommendation)-[:ASSERTS_ACTION]->(t:ActionAtValue) "
        "RETURN t.parameter AS param, t.value AS value, t.comparator AS comp, t.unit AS unit, "
        "t.action AS action, r.id AS rid, r.text AS text").records
    tbl = [{"param": r["param"], "value": r["value"], "comp": r["comp"], "unit": r["unit"],
            "action": r["action"], "rid": r["rid"], "text": r["text"] or ""} for r in rows]
    TABLE_F.write_text(json.dumps(tbl))
    return tbl


def hash_index(tbl: list[dict]) -> dict:
    idx = {}
    for row in tbl:
        idx.setdefault(row["param"], []).append(row)
    return idx


def hash_units(idx: dict, param, patient_val):
    """Pure-Python twin of action_reader.graph_units: no graph, same crossing filter -> [(rid, action, text)]."""
    out = []
    for row in idx.get(param, []):
        thr = C.to_patient_unit(param, row["value"], row["unit"])
        if thr is None:
            continue
        comp = (row["comp"] or "").strip().lower()
        comp = "" if comp in ("approx", "none", "~", "range") else comp
        if C.applies(row["action"], patient_val, comp, thr):
            out.append((row["rid"], row["action"], row["text"] or ""))
    return out


def main():
    # `global` must precede every use of the name in this function: the --table/--out defaults
    # read TABLE_F/OUT below, so declaring it after them is a SyntaxError.
    global TABLE_F, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gold", default=str(GOLD_F))
    ap.add_argument("--cand", default=str(CAND_F))
    ap.add_argument("--emb", default=str(EMB_F))
    ap.add_argument("--table", default=str(TABLE_F))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    load_dotenv(".env")

    TABLE_F, OUT = Path(args.table), Path(args.out)
    gold = json.loads(Path(args.gold).read_text())["gold"]
    vign = {(c["patient_id"], c["param"], c["value"]): c["vignette"]
            for c in json.loads(Path(args.cand).read_text())["cases"]}
    emb_f = Path(args.emb)
    emb = json.loads(emb_f.read_text()) if emb_f.exists() else {}
    cases = gold[:args.limit] if args.limit else gold

    drv = gr.get_driver()
    tbl = dump_table(drv)
    idx = hash_index(tbl)
    print(f"dumped {len(tbl)} ActionAtValue rows over {len(idx)} params -> {TABLE_F.name}", flush=True)

    def toks(texts):
        return int(sum(len(t.split()) for t in texts))

    rows = []
    miss_emb = 0
    for g in cases:
        param, val = g["param"], g["value"]
        key = (g["patient_id"], param, val)

        graph = C.graph_units(drv, param, val)                 # graph traversal
        hashu = hash_units(idx, param, val)                    # no traversal
        g_rids, h_rids = {r for r, _, _ in graph}, {r for r, _, _ in hashu}
        g_acts, h_acts = {a for _, a, _ in graph}, {a for _, a, _ in hashu}

        # dense-only (pure cosine over rec embeddings), no key constraint
        v = vign.get(key, "")
        if v in emb:
            qv = np.asarray(emb[v], dtype=np.float32)
        else:
            qv = np.asarray(gr.embed_queries([v])[0], dtype=np.float32) if v else None
            miss_emb += 1
        dense = gr._dense_recs(drv, qv, args.k) if qv is not None else []
        d_rids = {r.get("node_id") for r in dense}

        # vector+metadata filter: the exact-key candidates ranked by cosine, cut to k
        rank = {r.get("node_id"): i for i, r in enumerate(dense)}
        vm_rids = set(sorted(h_rids, key=lambda r: rank.get(r, 10 ** 9))[:args.k])

        inter = len(g_rids & h_rids)
        jac = inter / len(g_rids | h_rids) if (g_rids or h_rids) else 1.0
        rows.append({
            "key": "|".join(map(str, key)), "param": param, "value": val,
            "n_graph": len(g_rids), "n_hash": len(h_rids), "n_dense": len(d_rids),
            "hash_eq_graph_rids": g_rids == h_rids, "hash_eq_graph_actions": g_acts == h_acts,
            "rid_jaccard_hash_graph": round(jac, 4),
            "dense_recall_of_exactkey": round(len(d_rids & h_rids) / len(h_rids), 4) if h_rids else None,
            "vecmeta_recall_of_exactkey": round(len(vm_rids & h_rids) / len(h_rids), 4) if h_rids else None,
            "tokens_hash": toks([t for _, _, t in hashu]),
            "tokens_dense": toks([r.get("text") or "" for r in dense]),
        })
    drv.close()

    def frac(pred):
        xs = [r for r in rows if pred(r) is not None]
        return round(sum(1 for r in xs if pred(r)) / len(xs), 4) if xs else None

    def mean(fld):
        xs = [r[fld] for r in rows if r.get(fld) is not None]
        return round(float(np.mean(xs)), 4) if xs else None

    rep = {
        "n_cases": len(rows), "k": args.k, "n_actionatvalue_rows": len(tbl), "uncached_embeddings": miss_emb,
        "hash_index_equals_graph": {
            "rid_set_equality_rate": frac(lambda r: r["hash_eq_graph_rids"]),
            "action_set_equality_rate": frac(lambda r: r["hash_eq_graph_actions"]),
            "mean_rid_jaccard": mean("rid_jaccard_hash_graph"),
            "note": "1.0 => the value-keyed graph is a hash lookup; ASSERTS_ACTION is a key, not topology. "
                    "Identical retrieval sets give identical downstream reader scores by construction."},
        "similarity_cannot_substitute": {
            "mean_dense_only_recall_of_exactkey": mean("dense_recall_of_exactkey"),
            "mean_vecmeta_recall_of_exactkey": mean("vecmeta_recall_of_exactkey"),
            "note": "dense_only = pure top-k cosine over rec embeddings (the rec_units arm): the share of the "
                    "exact-key set it recovers. vecmeta = the same key set ranked by cosine."},
        "budget": {"mean_tokens_hash": mean("tokens_hash"), "mean_tokens_dense": mean("tokens_dense"),
                   "note": "token budgets reported so arms are matched on content, not just k."},
        "per_case": rows,
    }
    OUT.write_text(json.dumps(rep, indent=1))
    print("\n=== exact structured lookup vs graph topology (retrieval-level, no reader) ===")
    h = rep["hash_index_equals_graph"]
    print(f"hash_index == graph:  rid-set equality {h['rid_set_equality_rate']:.1%}  "
          f"action-set equality {h['action_set_equality_rate']:.1%}  mean Jaccard {h['mean_rid_jaccard']}")
    s = rep["similarity_cannot_substitute"]
    print(f"dense-only recall of the exact-key set: {s['mean_dense_only_recall_of_exactkey']:.1%}  "
          f"| vector+metadata-filter recall: {s['mean_vecmeta_recall_of_exactkey']:.1%}")
    print(f"tokens: hash {rep['budget']['mean_tokens_hash']} vs dense {rep['budget']['mean_tokens_dense']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
