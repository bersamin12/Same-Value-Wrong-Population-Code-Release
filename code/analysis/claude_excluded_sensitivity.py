#!/usr/bin/env python3
"""Re-score the raw-text action comparison with two of the three model judges.

Claude labels corpus population axes and also serves on the action panel.
This check rebuilds the raw-text reference set (vs_text / gold_text) from
recorded verdicts, keeping actions that both terra and grok46 mark APPLIES.
It then re-scores the cached predictions. The raw-text comparison is one
of the three main contrasts and needs no predicate-reachability calculation.

The script follows the aggregation in action_reference.py and the study's
firing-set bootstrap (10,000 draws, seed 20260728). It uses existing outputs.
It writes reports/m3/mimic/sensitivity/CLAUDE_EXCLUDED_SENSITIVITY_M3.json
for the \\RRevClaudeExcl macros in paper/generated_rev_claudeexcl.tex.

    python claude_excluded_sensitivity.py
"""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# INPUTS (results of the evaluation run; read here, not distributed)
#   reports/m3/mimic/c3_union.json                            per-case union of proposed actions
#   reports/m3/mimic/c3_judgments.jsonl                       one row per (case, action, judging seat)
#   reports/m3/mimic/r2/pop_fair_completeness_m3_kimi.json    cached per-case arm predictions
OUT = ROOT / "reports/m3/mimic/sensitivity/CLAUDE_EXCLUDED_SENSITIVITY_M3.json"

JUDGES = ("sonnet5", "terra", "grok46")
CLAUDE_EXCLUDED_PAIR = ("terra", "grok46")   # Both judges must vote APPLIES, as in strict2.
B, SEED = 10_000, 20260728


def build_gold_text_claude_excluded():
    union = json.loads((ROOT / "reports/m3/mimic/c3_union.json").read_text())
    rows = {}
    for line in (ROOT / "reports/m3/mimic/c3_judgments.jsonl").open():
        r = json.loads(line)
        rows[r["key"]] = r
    gold_text_ce = {}   # case_key -> sorted list of actions
    gold_text_majority_recheck = {}
    incomplete = 0
    for case in union["cases"]:
        ck = case["case_key"]
        ce_actions, maj_actions = [], []
        for action in sorted(case["actions"]):
            ak = f"{ck}|{action}"
            verd = {}
            for j in JUDGES:
                r = rows.get(f"{ak}|{j}")
                if r and r["status"] == "ok":
                    verd[j] = r["obj"]["verdict"]
            if len(verd) < len(JUDGES):
                incomplete += 1
                continue
            applies = [j for j in JUDGES if verd[j] == "APPLIES"]
            if len(applies) >= 2:
                maj_actions.append(action)
            if all(j in applies for j in CLAUDE_EXCLUDED_PAIR):
                ce_actions.append(action)
        gold_text_ce[ck] = sorted(ce_actions)
        gold_text_majority_recheck[ck] = sorted(maj_actions)
    return gold_text_ce, gold_text_majority_recheck, incomplete


def prf(pred_set, gold_set):
    if not gold_set:
        return None
    tp = len(pred_set & gold_set)
    rec = tp / len(gold_set)
    prec = tp / len(pred_set) if pred_set else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"recall": rec, "precision": prec, "f1": f1}


def fkey(firing_set):
    fs = firing_set or []
    return "|".join(sorted(fs)) if fs else None


def group_macro(rows_f1, arm):
    g = collections.defaultdict(list)
    for fk, arm_f1 in rows_f1:
        if arm_f1.get(arm):
            g[fk].append(arm_f1[arm]["f1"])
    return float(np.mean([np.mean(v) for v in g.values()])) if g else float("nan")


def paired_groups(rows_f1, a, b):
    g = collections.defaultdict(list)
    for fk, arm_f1 in rows_f1:
        pa, pb = arm_f1.get(a), arm_f1.get(b)
        if pa and pb:
            g[fk].append(pa["f1"] - pb["f1"])
    return {k: float(np.mean(v)) for k, v in g.items()}


def boot_ci(deltas, B, seed, alpha=0.05):
    keys = list(deltas)
    if not keys:
        return None
    vals = np.array([deltas[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    est = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)])
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": round(float(vals.mean()), 4), "ci_lo": round(float(lo), 4),
            "ci_hi": round(float(hi), 4), "n_groups": len(keys),
            "share_groups_positive": round(float((vals > 0).mean()), 4),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def main():
    gold_text_ce, gold_text_maj_recheck, incomplete = build_gold_text_claude_excluded()

    kimi = json.loads((ROOT / "reports/m3/mimic/r2/pop_fair_completeness_m3_kimi.json").read_text())
    assert kimi["scope"] == "recommendation" and kimi["gold_rule"] == "primary"
    per_case = kimi["per_case"]

    # Verify the replay by matching the frozen three-judge majority reference per case.
    mismatches = 0
    for c in per_case:
        recomputed_majority = gold_text_maj_recheck.get(c["key"], [])
        if sorted(recomputed_majority) != sorted(c["gold_text"]):
            mismatches += 1
    assert mismatches == 0, f"majority gold_text replay mismatch: {mismatches} cases"

    arms = kimi["arms"]
    rows_f1 = []
    n_gold_original, n_gold_ce = 0, 0
    n_cases_gold_shrinks, n_cases_gold_grows, n_cases_gold_unchanged_nonempty = 0, 0, 0
    for c in per_case:
        gold_orig = set(c["gold_text"])
        gold_ce = set(gold_text_ce.get(c["key"], []))
        if gold_orig:
            n_gold_original += 1
        if gold_ce:
            n_gold_ce += 1
        if gold_orig and gold_ce:
            if gold_ce < gold_orig:
                n_cases_gold_shrinks += 1
            elif gold_ce == gold_orig:
                n_cases_gold_unchanged_nonempty += 1
        fk = fkey(c.get("firing_set"))
        arm_f1 = {arm: prf(set(c["pred"][arm]), gold_ce) for arm in arms}
        rows_f1.append((fk, arm_f1))

    macro_f1 = {arm: round(group_macro(rows_f1, arm), 4) for arm in arms}
    declared = paired_groups(rows_f1, "hash_index", "reranked")
    conservative = paired_groups(rows_f1, "hash_index", "rec_units")
    declared_ci = boot_ci(declared, B, SEED)
    conservative_ci = boot_ci(conservative, B, SEED)

    out = {
        "generated_by": "code/analysis/claude_excluded_sensitivity.py",
        "purpose": "Claude-excluded action judging-panel sensitivity, raw-text (vs_text/gold_text) endpoint",
        "judge_panel_full": list(JUDGES),
        "claude_excluded_rule": f"{CLAUDE_EXCLUDED_PAIR[0]} AND {CLAUDE_EXCLUDED_PAIR[1]} both APPLIES (2-judge unanimous; sonnet5/Claude Sonnet 5 excluded)",
        "replay_validation": {"cases_checked": len(per_case), "majority_gold_text_mismatches": mismatches,
                               "note": "recomputed 3-judge majority gold_text from raw c3_judgments.jsonl verdicts reproduces the frozen kimi gold_text EXACTLY for all 420 cases"},
        "judging_incomplete_action_rows_skipped": incomplete,
        "gold_size_comparison": {
            "n_cases_with_gold_original_3judge_majority": n_gold_original,
            "n_cases_with_gold_claude_excluded_2judge_unanimous": n_gold_ce,
            "n_cases_gold_shrinks_without_claude": n_cases_gold_shrinks,
            "n_cases_gold_unchanged_nonempty": n_cases_gold_unchanged_nonempty,
            "note": "2-judge unanimity is a stricter rule than 3-judge majority by construction (loses recall), so this is a LOWER-BOUND sensitivity on gold size, not a like-for-like panel swap."
        },
        "macro_f1_vs_text_claude_excluded_gold": macro_f1,
        "raw_text_original_reference": {
            "source": "FINAL_RESULT_MANIFEST_M3.json t3.multiplicity.rows.gold_text",
            "point": 0.0815, "ci_lo": 0.017, "ci_hi": 0.146, "n_groups": 30, "arm_contrast": "hash_index-rec_units (conservative)"
        },
        "declared_contrast_hash_index_minus_reranked_claude_excluded": declared_ci,
        "conservative_contrast_hash_index_minus_rec_units_claude_excluded": conservative_ci,
        "reading": None,
    }
    reading_bits = []
    if declared_ci and declared_ci["excludes_zero"] and declared_ci["point"] > 0:
        reading_bits.append("declared contrast (hash_index-reranked) still excludes zero and stays positive without the Claude judge")
    elif declared_ci:
        reading_bits.append("declared contrast (hash_index-reranked) changes sign/inclusion-of-zero without the Claude judge")
    if conservative_ci and conservative_ci["excludes_zero"] and conservative_ci["point"] > 0:
        reading_bits.append("conservative contrast (hash_index-rec_units) still excludes zero and stays positive without the Claude judge")
    elif conservative_ci:
        reading_bits.append("conservative contrast (hash_index-rec_units) changes sign/inclusion-of-zero without the Claude judge")
    out["reading"] = "; ".join(reading_bits)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("WROTE", OUT.relative_to(ROOT))
    print(json.dumps({k: v for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
