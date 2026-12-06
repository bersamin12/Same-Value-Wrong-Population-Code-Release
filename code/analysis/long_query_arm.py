#!/usr/bin/env python3
"""Give the D2 embedding baseline the patient text the selector sees.

The structured query includes age, sex, risk tier, age band, established
conditions, and comorbidity flags. The selector also sees the problem list
(past_medical_history). This arm embeds the full PATIENT block to check
whether that extra information accounts for the selector's advantage.

It uses the primary Qwen3-Embedding-8B checkpoint locally. The same pass
re-scores the naive and structured queries to check that they reproduce
the frozen embedding results.

Given one cohort's stage-5 items, the script writes one JSON report under
reports/m3/dim2_revision/ with the three point estimates.

    python long_query_arm.py [--cohort mimic|nhanes|eicu]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")

# FROZEN_INPUTS (benchmark-construction outputs; read here, not distributed)
#   reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl  MIMIC-IV 2-AFC items
#   reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl   NHANES 2-AFC items
#   reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl       eICU 2-AFC items

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "evaluation"))

import build_pop_items as b                       # noqa: E402
from embed_local import texts_for, arm, WEIGHTS   # noqa: E402  the one text-set, scoring rule and weights pin

ITEMS = {
    "mimic": ROOT / "reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl",
    "nhanes": ROOT / "reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl",
    "eicu": ROOT / "reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl",
}
OUT = ROOT / "reports/m3/dim2_revision"


def long_query(v: dict, param: str) -> str:
    """Render the PATIENT block used by selector.read_prompt."""
    return (f"PATIENT: {v.get('age')} {v.get('sex')}\n"
            f"  conditions : {', '.join(v.get('cm_flags') or []) or 'none recorded'}\n"
            f"  problem list: {'; '.join(v.get('past_medical_history') or []) or 'none recorded'}\n"
            f"Which guideline {param} target applies to THIS patient's population?")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", default="mimic", choices=sorted(ITEMS))
    a = ap.parse_args()
    items = [json.loads(l) for l in ITEMS[a.cohort].open() if l.strip()]
    for it in items:
        it["pax"] = b.patient_axes(it["patient"])

    allt, q = texts_for(items)
    ql = {id(it): long_query(it["patient"], it["param"]) for it in items}
    texts = sorted(set(allt) | set(ql.values()))
    print(f"{a.cohort}: {len(items)} items, {len(texts)} distinct texts "
          f"(+{len(set(ql.values()))} long queries), encoding locally ...", flush=True)

    import torch
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(str(WEIGHTS), device="cuda", model_kwargs={"torch_dtype": torch.float16})
    M = m.encode(texts, batch_size=8, normalize_embeddings=True, show_progress_bar=False)
    emb = dict(zip(texts, np.asarray(M, dtype=np.float32)))

    arms = {"cosine_naive": arm(items, emb, q["naive"]),
            "cosine_enriched": arm(items, emb, q["enriched"]),
            "cosine_long_query": arm(items, emb, ql)}
    out = {"cohort": a.cohort, "n": len(items),
           "encoder": "Qwen3-Embedding-8B (local, the same weights as the primary encoder arm)",
           "spend_usd": 0.0,
           "query_definitions": {
               "enriched": "structured population summary (~60 words)",
               "long_query": "the selector's own PATIENT block, including the problem list"},
           "arms": {k: {"pairwise_accuracy": v["pairwise_accuracy"], "n": v["n"],
                        "below_encoder_tolerance": v["decision_margin"]["below_encoder_tolerance"]}
                    for k, v in arms.items()},
           "full": arms}
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"LONG_QUERY_RESULT_{a.cohort}.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["arms"].items():
        print(f"  {k:<20} {v['pairwise_accuracy']}  (n={v['n']}, fragile={v['below_encoder_tolerance']})")
    print(f"[write] {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
