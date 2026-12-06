#!/usr/bin/env python3
"""Check how text length and query instructions affect the D2 embedding baseline.

The original Cohere Embed v4 run caps each input at 2,048 characters.
The Qwen3-Embedding-8B run caps inputs at 2,048 tokens and omits the query
instruction supplied by the checkpoint. Each run for a cohort uses the
same items and text set.

* qwen_raw reuses the primary Qwen vectors.
* qwen_trunc2048 limits local Qwen to 2,048 characters.
* qwen_instruct uses the checkpoint's query prompt with full queries and
  raw, full candidate text.
* cohere_trunc2048 reuses the frozen 2,048-character Cohere vectors.
* cohere_full embeds full text through Bedrock with search_document for
  both queries and candidates.

The script writes vectors, point estimates without intervals, and an export
for the pooled applicability analysis to reports/m3/encoder_parity/. The
export retains patient IDs for the join to the connected-component map.
Paid calls go on the shared spend ledger and stop at the budget ceiling.

    python encoder_parity.py [--cohort mimic|nhanes|eicu|all] [--no-cohere] [--export-only]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")

# FROZEN_INPUTS (benchmark-construction outputs; read here, not distributed)
#   reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl  MIMIC-IV 2-AFC items
#   reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl   NHANES 2-AFC items
#   reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl       eICU 2-AFC items
#   reports/m3/<cohort>/EMBED_FREEZE[_<COHORT>]_M3E.{npy,json}              local encoder freeze
#   reports/m3/<cohort>/EMBED_FREEZE[_<COHORT>]_M3E_COHERE.{npy,json}       Cohere freeze (2048-char cut)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "evaluation"))

from dotenv import load_dotenv                       # noqa: E402
load_dotenv(ROOT / ".env")

import build_pop_items as b                          # noqa: E402
from embed_local import texts_for, arm, WEIGHTS      # noqa: E402  the one text-set, scoring rule and weights pin

ITEMS = {
    "mimic": ROOT / "reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl",
    "nhanes": ROOT / "reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl",
    "eicu": ROOT / "reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl",
}
FREEZE_QWEN = {
    "mimic": ROOT / "reports/m3/mimic/EMBED_FREEZE_M3E",
    "nhanes": ROOT / "reports/m3/nhanes/EMBED_FREEZE_NHANES_M3E",
    "eicu": ROOT / "reports/m3/eicu/EMBED_FREEZE_EICU_M3E",
}
FREEZE_COHERE = {k: Path(str(v) + "_COHERE") for k, v in FREEZE_QWEN.items()}

# Output directory. The per-decision export keeps this exact name because the pooled
# applicability analysis (dim2_pooled_posthoc_m3.py) reads it by path.
OUTDIR = ROOT / "reports/m3/encoder_parity"
SUMMARY = OUTDIR / "ENCODER_PARITY_RESULT.json"
PER_DECISION = OUTDIR / "S31_PER_DECISION.json"

MODEL = "cohere.embed-v4:0"
RATE_IN = 0.12                    # $/Mtok, Cohere list price
BATCH_COHERE = 32
CUT = 2048                        # characters, the cut the Cohere pass applies

# disease terms that a foil population can name; used only for the diagnostic split
COND = {"diabetes": ["diabet"], "ckd": ["ckd", "kidney", "renal"], "hf": ["heart failure", "hf"],
        "ascvd_established": ["cvd", "cardiovascular disease", "coronary", "stroke", "ascvd"],
        "hypertension_only": ["hypertens"], "dyslipidaemia_only": ["lipid", "cholesterol"]}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class NormDict(dict):
    """text -> vector map that ignores whitespace differences (the imported arm() looks up raw text)."""
    def __getitem__(self, k):
        return dict.__getitem__(self, norm(k))
    def __contains__(self, k):
        return dict.__contains__(self, norm(k))


def load_frozen(stem: Path) -> dict:
    meta = json.loads(stem.with_suffix(".json").read_text())
    vec = np.load(stem.with_suffix(".npy"))
    return NormDict({norm(t): vec[i] for t, i in meta["text_index"].items()})


def load_saved(prefix: str, cohort: str):
    """Reuse vectors this module already wrote (avoids re-encoding and re-paying)."""
    v, t = OUTDIR / f"{prefix}_{cohort}.npy", OUTDIR / f"{prefix}_{cohort}.texts.json"
    if v.exists() and t.exists():
        texts = json.loads(t.read_text()); m = np.load(v)
        if len(texts) == m.shape[0]:
            return NormDict({norm(x): m[i] for i, x in enumerate(texts)})
    return None


def lure(it: dict) -> str:
    conds = set(it["pax"]["disease_context"])
    tp = (it["candA"].get("population") or "").lower()
    fp = (it["candB"].get("population") or "").lower()
    for c, words in COND.items():
        for w in words:
            if w in fp and w not in tp:
                return "lure_in_foil" if c in conds else "foil_names_condition_patient_lacks"
    return "none"


_qwen = None


def qwen():
    global _qwen
    if _qwen is None:
        import torch
        from sentence_transformers import SentenceTransformer
        _qwen = SentenceTransformer(str(WEIGHTS), device="cuda",
                                    model_kwargs={"torch_dtype": torch.float16})
        _qwen.max_seq_length = 2048
    return _qwen


def embed_qwen(texts: list[str], prompt_name: str | None) -> np.ndarray:
    m = qwen()
    v = m.encode(texts, batch_size=2, normalize_embeddings=True, show_progress_bar=False,
                 convert_to_numpy=True, prompt_name=prompt_name)
    return v.astype(np.float32)


def embed_cohere(texts: list[str], cohort: str, R) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), BATCH_COHERE):
        batch = texts[i:i + BATCH_COHERE]              # FULL text, no cut
        with R._budget_lock:
            if R._spent >= R.BUDGET_USD:
                raise R.BudgetExhausted(f"ledger ${R._spent:.2f} >= ${R.BUDGET_USD}")
        t0 = time.time()
        resp = R._rt.invoke_model(modelId=MODEL, body=json.dumps(
            {"texts": batch, "input_type": "search_document", "embedding_types": ["float"]}))
        body = json.loads(resp["body"].read())
        vs = body["embeddings"]["float"]
        assert len(vs) == len(batch)
        est_tok = sum(len(t) for t in batch) // 4
        cost = est_tok * RATE_IN / 1e6
        total = R._charge(cost)
        with R._ledger_lock, open(R.LEDGER, "a") as f:
            f.write(json.dumps({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "protocol": R.PROTOCOL,
                "seat": "cohere_embed_v4", "model_id": MODEL,
                "stage": f"encoder_parity_fulltext_{cohort}",
                "cohort": cohort, "n_texts": len(batch), "dim": len(vs[0]),
                "input_type": "search_document", "est_in_tok": est_tok,
                "cost_usd": round(cost, 6), "latency_s": round(time.time() - t0, 1),
                "conformant": True, "cum_spend_usd": round(total, 4)}) + "\n")
        vecs.extend(vs)
    m = np.asarray(vecs, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def per_item(items, emb, qd) -> list[tuple[bool, float]]:
    out = []
    for it in items:
        qv = emb[norm(qd[id(it)])]
        sa = float(emb[norm(it["candA"]["text"])] @ qv)
        sb = float(emb[norm(it["candB"]["text"])] @ qv)
        out.append((sa >= sb, sa - sb))
    return out


def load_items(cohort: str) -> list[dict]:
    items = [json.loads(l) for l in ITEMS[cohort].open() if l.strip()]
    for it in items:
        it["pax"] = b.patient_axes(it["patient"])
    return items


def run_cohort(cohort: str, do_cohere: bool) -> dict:
    items = load_items(cohort)
    allt, q = texts_for(items)
    text_list = sorted(allt)
    queries = sorted(set(q["naive"].values()) | set(q["enriched"].values()))
    cands = [t for t in text_list if t not in set(queries)]
    n_long = sum(len(t) > CUT for t in cands)
    print(f"\n== {cohort}: {len(items)} items, {len(text_list)} texts "
          f"({len(queries)} queries, {len(cands)} candidates, {n_long} candidates > {CUT} chars)", flush=True)

    embs: dict[str, dict] = {}
    embs["qwen_raw"] = load_frozen(FREEZE_QWEN[cohort])
    embs["cohere_trunc2048"] = load_frozen(FREEZE_COHERE[cohort])

    # local Qwen, 2048-character cut: parity with the cut the Cohere pass applies
    saved = load_saved("qwen_trunc2048", cohort)
    if saved is None:
        t0 = time.time()
        v = embed_qwen([t[:CUT] for t in text_list], None)
        saved = NormDict({norm(t): v[i] for i, t in enumerate(text_list)})
        OUTDIR.mkdir(parents=True, exist_ok=True)
        np.save(OUTDIR / f"qwen_trunc2048_{cohort}.npy", v)
        (OUTDIR / f"qwen_trunc2048_{cohort}.texts.json").write_text(json.dumps(text_list))
        print(f"  qwen_trunc2048 done {time.time()-t0:.0f}s", flush=True)
    embs["qwen_trunc2048"] = saved

    # local Qwen, checkpoint query prompt on queries, raw full-text candidates
    saved = load_saved("qwen_instruct", cohort)
    if saved is None:
        t0 = time.time()
        vq = embed_qwen(queries, "query")
        vc = embed_qwen(cands, None)
        saved = NormDict({**{norm(t): vq[i] for i, t in enumerate(queries)},
                          **{norm(t): vc[i] for i, t in enumerate(cands)}})
        OUTDIR.mkdir(parents=True, exist_ok=True)
        np.save(OUTDIR / f"qwen_instruct_{cohort}.npy", np.vstack([vq, vc]))
        (OUTDIR / f"qwen_instruct_{cohort}.texts.json").write_text(json.dumps(queries + cands))
        print(f"  qwen_instruct done {time.time()-t0:.0f}s", flush=True)
    embs["qwen_instruct"] = saved

    if do_cohere:
        saved = load_saved("cohere_full", cohort)
        if saved is None:
            import runner as R          # Bedrock client, ledger and budget refusal
            t0 = time.time()
            m = embed_cohere(text_list, cohort, R)
            saved = NormDict({norm(t): m[i] for i, t in enumerate(text_list)})
            OUTDIR.mkdir(parents=True, exist_ok=True)
            np.save(OUTDIR / f"cohere_full_{cohort}.npy", m)
            (OUTDIR / f"cohere_full_{cohort}.texts.json").write_text(json.dumps(text_list))
            print(f"  cohere_full done {time.time()-t0:.0f}s (ledger ${R._spent:.4f})", flush=True)
        embs["cohere_full"] = saved

    out = {"cohort": cohort, "n": len(items), "n_candidates_over_cut": n_long, "arms": {},
           "joint_vs_qwen_raw": {}, "lure_split_enriched": {}}
    res = {}
    for name, emb in embs.items():
        out["arms"][name] = {"cosine_naive": arm(items, emb, q["naive"]),
                             "cosine_enriched": arm(items, emb, q["enriched"])}
        res[name] = per_item(items, emb, q["enriched"])
        print(f"  {name:16s} naive {out['arms'][name]['cosine_naive']['pairwise_accuracy']:.4f}  "
              f"enriched {out['arms'][name]['cosine_enriched']['pairwise_accuracy']:.4f}", flush=True)
    base = res["qwen_raw"]
    for name, r in res.items():
        if name == "qwen_raw":
            continue
        c = Counter((a[0], b_[0]) for a, b_ in zip(base, r))
        out["joint_vs_qwen_raw"][name] = {f"qwen_raw={k[0]},{name}={k[1]}": v for k, v in c.items()}
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for i, it in enumerate(items):
        k = lure(it)
        for name, r in res.items():
            agg[k][name][0] += 1
            agg[k][name][1] += int(r[i][0])
    out["lure_split_enriched"] = {k: {n: {"n": v[0], "acc": round(v[1] / v[0], 4)} for n, v in d.items()}
                                  for k, d in agg.items()}
    for k, d in out["lure_split_enriched"].items():
        print(f"  split {k:36s} " + "  ".join(f"{n} {v['acc']:.2f}" for n, v in d.items()) + f"  (n={d['qwen_raw']['n']})")
    # per-item rows for later inspection (no patient text)
    out["per_item"] = [{"pair_key": it["pair_key"], "param": it["param"], "split": lure(it),
                        **{name: {"correct": r[i][0], "margin": round(r[i][1], 5)} for name, r in res.items()}}
                       for i, it in enumerate(items)]
    return out


def export_per_decision(results: dict) -> None:
    """Re-score qwen_instruct and cohere_full from saved vectors.

    Keep the patient IDs needed to join the connected-component map for the
    pooled bootstrap. This step makes no embedding calls.
    """
    out = {"source": "saved encoder vectors (qwen_instruct_*.npy, cohere_full_*.npy) re-scored with "
                     "the one arm() definition; structured query",
           "cohorts": {}}
    for cohort in ("mimic", "nhanes", "eicu"):
        items = load_items(cohort)
        _, q = texts_for(items)
        rows = {}
        for name in ("qwen_instruct", "cohere_full"):
            emb = load_saved(name, cohort); assert emb is not None, (name, cohort)
            a = arm(items, emb, q["enriched"])
            want = results["cohorts"][cohort]["arms"][name]["cosine_enriched"]["pairwise_accuracy"]
            assert abs(a["pairwise_accuracy"] - want) < 1e-4, (cohort, name, a["pairwise_accuracy"], want)
            per = []
            for it in items:
                qv = emb[q["enriched"][id(it)]]
                sa = float(emb[it["candA"]["text"]] @ qv); sb = float(emb[it["candB"]["text"]] @ qv)
                per.append({"patient_id": str(it["patient"]["patient_id"]), "param": it["param"],
                            "pair_key": it["pair_key"], "correct": bool(sa >= sb)})
            rows[name] = {"pairwise_accuracy": a["pairwise_accuracy"], "per_decision": per}
            print(f"{cohort} {name}: {a['pairwise_accuracy']:.4f} reproduces {want:.4f}; n={len(per)}; "
                  f"unique (patient,param)={len({(p['patient_id'], p['param']) for p in per})}")
        out["cohorts"][cohort] = rows
    OUTDIR.mkdir(parents=True, exist_ok=True)
    PER_DECISION.write_text(json.dumps(out, indent=1))
    print("wrote", PER_DECISION.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="all", choices=["all", *ITEMS])
    ap.add_argument("--no-cohere", action="store_true")
    ap.add_argument("--export-only", action="store_true",
                    help="re-score the per-decision export from the saved vectors only")
    a = ap.parse_args()
    if a.export_only:
        export_per_decision(json.loads(SUMMARY.read_text()))
        return
    cohorts = list(ITEMS) if a.cohort == "all" else [a.cohort]
    prev = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    results = {"generated_on": str(date.today()),
               "scope": "encoder-configuration check; point estimates only; no interval; "
                        "outside the comparator pool of the applicability contrast",
               "qwen_query_prompt": json.loads(
                   (WEIGHTS / "config_sentence_transformers.json").read_text())["prompts"]["query"],
               "cut_chars": CUT, "cohorts": prev.get("cohorts", {})}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for c in cohorts:
        results["cohorts"][c] = run_cohort(c, not a.no_cohere)
        SUMMARY.write_text(json.dumps(results, indent=1))
    print("\nwrote", SUMMARY.relative_to(ROOT))
    if not a.no_cohere and set(results["cohorts"]) >= set(ITEMS):
        export_per_decision(results)


if __name__ == "__main__":
    main()
