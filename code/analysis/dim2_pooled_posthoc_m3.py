#!/usr/bin/env python3
"""Pool the D2 selector comparison across cohorts.

Each cohort has 7 to 12 connected components and a minimum detectable
effect larger than the baseline's remaining headroom. The three cohorts
use the same target-versus-foil design and component clustering, so this
analysis applies Rule 1 baseline re-selection across all three. It reports
paired intervals for Cohere Embed v4 and the instruction-prefixed Qwen arm.

The component bootstrap uses 10,000 draws and seed 20260728. The output
records a hash of each frozen input. All judgments and vectors are cached.

* pooled_reselect chooses the best eligible arm by pooled accuracy in each draw.
* per_cohort_reselect chooses an arm separately for each cohort in each draw,
  then weights the selected baselines by decision count. This is the main
  estimate and allows different cohorts to select different baselines.

    python dim2_pooled_posthoc_m3.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

# FROZEN_INPUTS (benchmark-construction outputs; not distributed with this release)
#   reports/m3/<cohort>/stage5_m3e/stage5_items_*_m3e.jsonl     benchmark items per cohort
#   reports/m3/<cohort>/stage5_m3e/stage5_trap_*_m3e.json       per-arm per-item correctness
#   reports/m3/<cohort>/EMBED_FREEZE_*_M3E_COHERE.{npy,json}    frozen Cohere Embed v4 vectors
#   reports/m3/<cohort>/PAIR_CLUSTER_MAP_M3E.json               component map (MIMIC)
#   reports/m3/<cohort>/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json   component map (external)
#   reports/m3/<cohort>/PRIMARY_COMPARATOR_M3E.json             eligible comparator pool
#   reports/m3/encoder_parity/S31_PER_DECISION.json
#                                                               instruction-prefix encoder arm,
#                                                               per decision with patient ids

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "evaluation"))

import build_pop_items as b                  # noqa: E402
from embed_local import texts_for            # noqa: E402  the texts the two cosine arms embed

SEED, B = 20260728, 10000
ELIGIBLE = ["cosine_naive", "cosine_enriched", "reranker_bare", "reranker_enriched"]
SELECTORS = ["kimi", "mistral"]
OUT = ROOT / "reports/m3/dim2_pooled/DIM2_POOLED_POSTHOC_M3.json"
# the instruction-prefixed Qwen encoder arm, scored per decision with patient ids
QINSTR = json.loads((ROOT / "reports/m3/encoder_parity/"
                     "S31_PER_DECISION.json").read_text())

COH = {
    "mimic": dict(items=ROOT / "reports/m3/mimic/stage5_m3e/stage5_items_combined_resolvable_m3e.jsonl",
                  cohere=ROOT / "reports/m3/mimic/EMBED_FREEZE_M3E_COHERE",
                  trap=ROOT / "reports/m3/mimic/stage5_m3e/stage5_trap_combined_resolvable_m3e.json",
                  cmap=ROOT / "reports/m3/mimic/PAIR_CLUSTER_MAP_M3E.json",
                  comp=ROOT / "reports/m3/mimic/PRIMARY_COMPARATOR_M3E.json", exploratory=False),
    "nhanes": dict(items=ROOT / "reports/m3/nhanes/stage5_m3e/stage5_items_nhanes_resolvable_m3e.jsonl",
                   cohere=ROOT / "reports/m3/nhanes/EMBED_FREEZE_NHANES_M3E_COHERE",
                   trap=ROOT / "reports/m3/nhanes/stage5_m3e/stage5_trap_nhanes_resolvable_m3e.json",
                   cmap=ROOT / "reports/m3/nhanes/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json",
                   comp=ROOT / "reports/m3/nhanes/PRIMARY_COMPARATOR_M3E.json", exploratory=False),
    "eicu": dict(items=ROOT / "reports/m3/eicu/stage5_m3e/stage5_items_eicu_resolvable_m3e.jsonl",
                 cohere=ROOT / "reports/m3/eicu/EMBED_FREEZE_EICU_M3E_COHERE",
                 trap=ROOT / "reports/m3/eicu/stage5_m3e/stage5_trap_eicu_resolvable_m3e.json",
                 cmap=ROOT / "reports/m3/eicu/stage5_m3e/CHECKPOINT2_COMPONENT_MAP_M3E.json",
                 comp=ROOT / "reports/m3/eicu/PRIMARY_COMPARATOR_M3E.json", exploratory=True),
}
COLS = SELECTORS + ELIGIBLE + ["cohere_enriched", "qwen_instruct"]      # column order inside every component matrix


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def load_cohort(name: str, c: dict) -> tuple[list[np.ndarray], list[str], dict]:
    comp = json.loads(c["comp"].read_text())
    if list(comp["eligible_baseline_arms"]) != ELIGIBLE:
        raise SystemExit(f"{name}: eligible pool {comp['eligible_baseline_arms']} != {ELIGIBLE}")
    items = [json.loads(l) for l in c["items"].open() if l.strip()]
    for it in items:
        it["pax"] = b.patient_axes(it["patient"])
    meta = json.loads((c["cohere"].with_suffix(".json")).read_text())
    if meta["items_sha256_16"] != sha16(c["items"]):
        raise SystemExit(f"{name}: Cohere freeze was built on different items")
    M = np.load(c["cohere"].with_suffix(".npy"))
    if hashlib.sha256(M.tobytes()).hexdigest()[:16] != meta["vectors_sha256_16"]:
        raise SystemExit(f"{name}: Cohere vectors drifted from freeze manifest")
    ti = meta["text_index"]; _, q = texts_for(items)
    cohere = {}
    for it in items:
        qv = M[ti[q["enriched"][id(it)]]]
        sa = float(M[ti[it["candA"]["text"]]] @ qv); sb = float(M[ti[it["candB"]["text"]]] @ qv)
        cohere[(str(it["patient"]["patient_id"]), it["param"])] = 1.0 if sa >= sb else 0.0  # candA = target
    qwi = {(r["patient_id"], r["param"]): 1.0 if r["correct"] else 0.0
           for r in QINSTR["cohorts"][name]["qwen_instruct"]["per_decision"]}
    if set(qwi) != set(cohere):
        raise SystemExit(f"{name}: instruction-prefix decisions != Cohere-scored decisions")
    trap = json.loads(c["trap"].read_text()); cmap = json.loads(c["cmap"].read_text())
    rec2c = {r: cc["component_id"] for cc in cmap["components"] for r in cc["recommendations"]}
    rows: dict[tuple, dict] = {}
    for a in SELECTORS + ELIGIBLE:
        for r in trap["per_item"][a]:
            k = (str(r["patient_id"]), r["param"])
            rows.setdefault(k, {"c": rec2c[r["pair_key"].split("|", 1)[0]]})[a] = 1.0 if str(r["correct"]) == "True" else 0.0
    if set(rows) != set(cohere):
        raise SystemExit(f"{name}: trap decisions != Cohere-scored decisions")
    if any(len(v) != len(SELECTORS + ELIGIBLE) + 1 for v in rows.values()):
        raise SystemExit(f"{name}: an arm is missing rows")
    comps = sorted({v["c"] for v in rows.values()})
    groups = [np.array([[rows[k][a] for a in SELECTORS + ELIGIBLE] + [cohere[k], qwi[k]]
                        for k, v in rows.items() if v["c"] == cc]) for cc in comps]
    acc = np.concatenate(groups, 0).mean(0)
    rep = {"n_decisions": len(rows), "n_components": len(comps),
           "cohere_enriched_reproduced": round(float(acc[6]), 4),
           "qwen_instruct_reproduced": round(float(acc[7]), 4),
           "qwen_instruct_frozen": QINSTR["cohorts"][name]["qwen_instruct"]["pairwise_accuracy"],
           "cohere_enriched_frozen": meta["cosine_arms"]["cosine_enriched"]["pairwise_accuracy"],
           "kimi": round(float(acc[0]), 4), "mistral": round(float(acc[1]), 4),
           "cosine_naive": round(float(acc[2]), 4), "cosine_enriched": round(float(acc[3]), 4),
           "reranker_bare": round(float(acc[4]), 4), "reranker_enriched": round(float(acc[5]), 4)}
    if abs(rep["qwen_instruct_reproduced"] - rep["qwen_instruct_frozen"]) > 1e-4:
        raise SystemExit(f"{name}: instruction-prefix arm does not reproduce the frozen value")
    if abs(rep["cohere_enriched_reproduced"] - rep["cohere_enriched_frozen"]) > 1e-4:
        raise SystemExit(f"{name}: Cohere arm does not reproduce the frozen value")
    src = {str(c[k].relative_to(ROOT)) if k != "cohere" else str(c[k].with_suffix(".npy").relative_to(ROOT)):
           sha16(c[k] if k != "cohere" else c[k].with_suffix(".npy")) for k in ("items", "trap", "cmap", "comp", "cohere")}
    return groups, [f"{name}:{cc}" for cc in comps], {"reproduction": rep, "sources": src}


def bootstrap(groups: list[np.ndarray], cohort_of: list[str], rng) -> dict:
    G = len(groups); n = sum(len(g) for g in groups)
    full = np.concatenate(groups, 0)
    kimi, mistral = full[:, 0].mean(), full[:, 1].mean()
    base_pooled = full[:, 2:6].mean(0); cohere = full[:, 6].mean(); qwi = full[:, 7].mean()
    # point estimates
    best_pooled = base_pooled.max()
    per_c = {}
    for c in sorted(set(cohort_of)):
        m = np.concatenate([g for g, cc in zip(groups, cohort_of) if cc == c], 0)
        per_c[c] = (m[:, 2:6].mean(0), len(m))
    best_perc = sum(v[0].max() * v[1] for v in per_c.values()) / n
    S = {"kimi": [], "mistral": [], "cohere": [], "base_pooled": [], "base_perc": [], "cos_enr": [], "cos_naive": [],
         "rr_bare": [], "rr_enr": [], "qwi": []}
    for _ in range(B):
        idx = rng.integers(0, G, G)
        Mx = np.concatenate([groups[i] for i in idx], 0)
        S["kimi"].append(Mx[:, 0].mean()); S["mistral"].append(Mx[:, 1].mean()); S["cohere"].append(Mx[:, 6].mean()); S["qwi"].append(Mx[:, 7].mean())
        S["cos_enr"].append(Mx[:, 3].mean()); S["cos_naive"].append(Mx[:, 2].mean()); S["rr_bare"].append(Mx[:, 4].mean()); S["rr_enr"].append(Mx[:, 5].mean())
        S["base_pooled"].append(Mx[:, 2:6].mean(0).max())
        # per-cohort re-selection inside the replicate
        tot, nn = 0.0, 0
        for c in per_c:
            sel = [groups[i] for i in idx if cohort_of[i] == c]
            if sel:
                m = np.concatenate(sel, 0); tot += m[:, 2:6].mean(0).max() * len(m); nn += len(m)
        S["base_perc"].append(tot / nn)
    S = {k: np.asarray(v) for k, v in S.items()}

    def ci(arr): lo, hi = np.percentile(arr, [2.5, 97.5]); return round(float(lo), 4), round(float(hi), 4)
    def contrast(pt, arr):
        lo, hi = ci(arr); return {"point": round(float(pt), 4), "ci_lo": lo, "ci_hi": hi, "excludes_zero": bool(lo > 0 or hi < 0)}
    out = {"n_decisions": int(n), "n_components": int(G),
           "ladder": {k: {"acc": round(float(v), 4), "ci": ci(S[s])} for k, v, s in
                      (("kimi", kimi, "kimi"), ("mistral", mistral, "mistral"), ("cohere_enriched", cohere, "cohere"),
                       ("cosine_naive", base_pooled[0], "cos_naive"), ("cosine_enriched", base_pooled[1], "cos_enr"), ("reranker_bare", base_pooled[2], "rr_bare"),
                       ("reranker_enriched", base_pooled[3], "rr_enr"), ("qwen_instruct", qwi, "qwi"))},
           "per_cohort_reselect": {
               "kimi_minus_baseline": contrast(kimi - best_perc, S["kimi"] - S["base_perc"]),
               "mistral_minus_baseline": contrast(mistral - best_perc, S["mistral"] - S["base_perc"]),
               "cohere_minus_baseline": contrast(cohere - best_perc, S["cohere"] - S["base_perc"]),
               "qwen_instruct_minus_baseline": contrast(qwi - best_perc, S["qwi"] - S["base_perc"])},
           "pooled_reselect": {
               "kimi_minus_baseline": contrast(kimi - best_pooled, S["kimi"] - S["base_pooled"]),
               "mistral_minus_baseline": contrast(mistral - best_pooled, S["mistral"] - S["base_pooled"]),
               "cohere_minus_baseline": contrast(cohere - best_pooled, S["cohere"] - S["base_pooled"]),
               "qwen_instruct_minus_baseline": contrast(qwi - best_pooled, S["qwi"] - S["base_pooled"])},
           "qwen_instruct_vs_cosine_enriched": contrast(qwi - base_pooled[1], S["qwi"] - S["cos_enr"]),
           "cohere_vs_selector": {
               "cohere_minus_kimi": contrast(cohere - kimi, S["cohere"] - S["kimi"]),
               "cohere_minus_mistral": contrast(cohere - mistral, S["cohere"] - S["mistral"])},
           "reranker_minus_chance": {"bare": contrast(base_pooled[2] - 0.5, S["rr_bare"] - 0.5),
                                     "enriched": contrast(base_pooled[3] - 0.5, S["rr_enr"] - 0.5)}}
    # leave-one-component-out on the headline (kimi minus the per-cohort re-selected baseline)
    loo = []
    for j in range(G):
        gg = [g for i, g in enumerate(groups) if i != j]; cc = [c for i, c in enumerate(cohort_of) if i != j]
        m = np.concatenate(gg, 0); nn = len(m); tot = 0.0
        for c in set(cc):
            mm = np.concatenate([g for g, x in zip(gg, cc) if x == c], 0); tot += mm[:, 2:6].mean(0).max() * len(mm)
        loo.append(m[:, 0].mean() - tot / nn)
    out["loo_kimi_minus_baseline"] = {"min": round(float(min(loo)), 4), "max": round(float(max(loo)), 4),
                                      "all_positive": bool(min(loo) > 0), "n_refits": G}
    out["component_direction_kimi_vs_cosine_enriched"] = {
        "favor_selector": int(sum(g[:, 0].mean() > g[:, 3].mean() for g in groups)),
        "tie": int(sum(g[:, 0].mean() == g[:, 3].mean() for g in groups)),
        "favor_baseline": int(sum(g[:, 0].mean() < g[:, 3].mean() for g in groups))}
    return out


def main() -> None:
    per = {}; groups_all, coh_all = [], []
    for name, c in COH.items():
        g, ids, info = load_cohort(name, c); per[name] = info
        groups_all += g; coh_all += [name] * len(g)
    rng = np.random.default_rng(SEED)
    pooled3 = bootstrap(groups_all, coh_all, rng)
    keep = [i for i, c in enumerate(coh_all) if not COH[c]["exploratory"]]
    rng = np.random.default_rng(SEED)
    pooled_declared = bootstrap([groups_all[i] for i in keep], [coh_all[i] for i in keep], rng)
    # MIMIC-only paired Cohere-vs-selector (same clustering as t2.primary)
    mi = [i for i, c in enumerate(coh_all) if c == "mimic"]
    rng = np.random.default_rng(SEED)
    mimic_only = bootstrap([groups_all[i] for i in mi], [coh_all[i] for i in mi], rng)
    res = {
        "generated_by": "dim2_pooled_posthoc_m3.py", "generated_on": str(date.today()),
        "protocol": "ml4h_2026_bedrock/m3", "seed": SEED, "B": B,
        "status": "DESCRIPTIVE pooled analysis, added after the per-cohort verdicts; NOT the "
                  "declared endpoint (which fixes per-cohort contrasts). Reported as a labelled "
                  "pooled analysis explaining the per-cohort nulls (minimum detectable effect "
                  "above the available headroom), never as the declared endpoint.",
        "estimand": "selector decision-weighted accuracy minus the best eligible embedding/ranked arm, "
                    "re-selected inside every bootstrap replicate (the declared estimator, Rule 1 "
                    "re-selection), run once over the union of the three cohorts' connected components",
        "clustering_unit": "connected component (cohort-prefixed; components never span cohorts)",
        "eligible_baseline_arms": ELIGIBLE,
        "headline_variant": "per_cohort_reselect (baseline re-selected within cohort, then pooled)",
        "per_cohort": per,
        "pooled_three_cohorts": pooled3,
        "pooled_declared_cohorts_mimic_nhanes": pooled_declared,
        "mimic_only_cohere_paired": {"n_decisions": mimic_only["n_decisions"], "n_components": mimic_only["n_components"],
                                     "cohere_vs_selector": mimic_only["cohere_vs_selector"],
                                     "cohere_minus_baseline": mimic_only["per_cohort_reselect"]["cohere_minus_baseline"]},
        "qwen_instruct_reference": "reports/m3/encoder_parity/S31_PER_DECISION.json "
                                   "(saved encoder vectors re-scored with patient ids); descriptive, "
                                   "outside the declared comparator pool; never enters the re-selected baseline",
        "long_query_reference": "reports/m3/dim2_revision/LONG_QUERY_RESULT_<cohort>.json (point estimates only)",
        "cautions": [
            "The Cohere Embed v4 arm is itself outside the declared comparator pool; its "
            "interval here is descriptive.",
            "Cross-encoder below-chance is a MIMIC-only observation; pooled, both reranker arms include 0.5.",
            "eICU is the exploratory cohort declared before scoring; the declared-cohort pool (MIMIC+NHANES) is reported separately.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}")
    for lab, blk in (("3 cohorts", pooled3), ("MIMIC+NHANES", pooled_declared)):
        h = blk["per_cohort_reselect"]
        print(f"[{lab}] n={blk['n_decisions']} comps={blk['n_components']}  "
              f"kimi-base {h['kimi_minus_baseline']}  mistral-base {h['mistral_minus_baseline']}  "
              f"cohere-base {h['cohere_minus_baseline']}  LOO {blk['loo_kimi_minus_baseline']}")
    print("mimic cohere-kimi", mimic_only["cohere_vs_selector"])


if __name__ == "__main__":
    main()
