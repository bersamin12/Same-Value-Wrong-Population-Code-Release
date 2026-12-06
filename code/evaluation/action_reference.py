#!/usr/bin/env python3
"""Render the D3 action prompts and assemble the reference sets from panel votes.

The proposer identifies actions supported by the guideline excerpts for
a patient. Three judges vote on each proposed action. runner.py uses the
prompts and sends the Bedrock requests.

The primary rule keeps actions with at least two APPLIES votes.
The unanimous check requires three APPLIES votes. strict2 requires APPLIES
from sonnet5 and terra. If any vote is missing, report the action as unjudged.

    python action_reference.py --build all
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# FROZEN_INPUTS: produced by the benchmark-construction run; read here, not distributed.
#   reports/mimic/benchmark/action_candidates.json  patient cases, each with its excerpt windows
#   reports/m3/mimic/c3_union.json                  per-case union of the proposers' action sets
#   reports/m3/mimic/c3_judgments.jsonl             one row per (case, action, judging seat)
CAND = ROOT / "reports/mimic/benchmark/action_candidates.json"
UNION = ROOT / "reports/m3/mimic/c3_union.json"
JUDGMENTS = ROOT / "reports/m3/mimic/c3_judgments.jsonl"
GOLD_OUT = ROOT / "reports/m3/mimic/pop_fair_gold_m3.json"
VOTES_OUT = ROOT / "reports/m3/mimic/pop_fair_gold_votes_m3.json"

# ---------------------------------------------------------------- prompt surface
# Verdict vocabulary; the judge response schema in contracts.py enumerates the same labels.
LABELS = ("APPLIES", "DOES_NOT_APPLY", "NOT_ESTABLISHED")

ACTIONS = ("treat_to_target", "start_or_initiate", "stop_or_avoid", "adjust_dose",
           "refer", "screen_or_diagnose", "eligibility_criterion", "monitor_or_repeat")
GLOSS = {
    "treat_to_target": "aim treatment toward a numeric goal for this parameter",
    "start_or_initiate": "start or initiate a treatment/medication",
    "stop_or_avoid": "stop, withhold, or avoid a treatment",
    "adjust_dose": "adjust or titrate a dose",
    "refer": "refer the patient (e.g. to a specialist / for dialysis planning)",
    "screen_or_diagnose": "screen for, diagnose, or confirm a condition",
    "eligibility_criterion": "use the value as an eligibility/threshold criterion for an intervention",
    "monitor_or_repeat": "monitor, recheck, or repeat the measurement",
}


def _recent(readings):
    good = [r for r in readings if str(r.get("value", "")).replace(".", "", 1).replace("-", "").isdigit()]
    if not good:
        return None
    r = min(good, key=lambda r: r.get("days_before_admission", 10**9))
    return float(r["value"])


def vignette(v: dict) -> str:
    """Render a compact private case summary using the most recent lab values."""
    labs = []
    for cat, items in (v.get("labs") or {}).items():
        for it in items:
            rv = _recent(it.get("readings") or [])
            if rv is not None:
                labs.append(f"{it['name']} {rv}{(' ' + it['unit']) if it.get('unit') else ''}")
    egfr = (v.get("egfr_estimate") or {}).get("value")
    parts = [f"Age {v.get('age')}, {v.get('sex')}.",
             f"Problems: {', '.join(v.get('cm_flags') or []) or 'none listed'}.",
             f"PMH: {'; '.join((v.get('past_medical_history') or [])[:8])}." if v.get("past_medical_history") else "",
             f"eGFR estimate {egfr} mL/min/1.73." if egfr is not None else "",
             f"UACR {v['uacr']} mg/g." if v.get("uacr") is not None else "",
             ("Recent labs: " + "; ".join(labs[:18]) + ".") if labs else ""]
    return " ".join(p for p in parts if p)


PROPOSE_PROMPT = """You are building a reference answer from PRIMARY guideline text. Below is a patient, then
numbered excerpts taken verbatim from clinical guideline documents that mention {param} near a threshold this
patient's value crosses. Decide which ACTIONS the guidelines direct FOR THIS PATIENT — an action counts only if
(a) the patient's {param} = {value} {unit} actually crosses the stated threshold AND (b) the patient matches the
population the excerpt is written for. Ignore excerpts that are about a different population or that the value
does not actually trigger.

CRITICAL — PARAMETER IDENTITY: the triggering threshold or numeric goal MUST be about {param} itself (in {unit}).
An excerpt may also mention OTHER parameters' targets — e.g. a blood-pressure goal (130/80 mmHg), an LDL/lipid
goal (mg/dL, mmol/L), or an eGFR cutoff (mL/min) — that co-occur in the same passage. Those are NOT {param}
actions: do NOT propose an action whose numeric target belongs to a different parameter than {param}.

PATIENT
{vignette}

EXCERPTS
{excerpts}

ACTION VOCABULARY (choose only from these):
{vocab}

Return JSON: {{"applicable": [{{"action": <one of the vocabulary keys>, "windows": [<excerpt numbers>],
"why": "<short reason this applies to THIS patient>"}}]}}. Include an action at most once. If none apply,
return an empty list."""

JUDGE_PROMPT = """Verify one proposed guideline action for a specific patient against the supporting excerpt(s).

PATIENT
{vignette}

PROPOSED ACTION: {action} — {gloss}
SUPPORTING EXCERPT(S):
{support}

Does the guideline text genuinely direct THIS action FOR THIS PATIENT — i.e. the patient's {param}={value}{unit}
crosses the threshold AND the patient matches the population the text addresses?
IMPORTANT: the action must concern {param} SPECIFICALLY. If the excerpt's numeric threshold or goal is for a
DIFFERENT parameter (e.g. a blood-pressure target like 130/80 mmHg, an LDL/lipid target, or an eGFR cutoff) that
merely co-occurs with {param} in the text, reply `VERDICT: DOES_NOT_APPLY`.
Reply on the last line exactly `VERDICT: APPLIES`, `VERDICT: DOES_NOT_APPLY`, or `VERDICT: NOT_ESTABLISHED`."""


def vocab_block() -> str:
    """The ACTION VOCABULARY block interpolated into PROPOSE_PROMPT."""
    return "\n".join(f"  {k}: {v}" for k, v in GLOSS.items())


def render_excerpts(windows: list[dict]) -> str:
    """Number the case's guideline windows [0..n-1] for the proposer prompt."""
    return "\n".join(f"[{i}] ({w['doc']}) {w['window']}" for i, w in enumerate(windows))


def render_support(windows: list[dict], ids: list[int]) -> str:
    """The supporting excerpt block for one proposed action: the windows the proposers
    cited for it, in prompt order."""
    return "\n".join(f"- ({windows[i]['doc']}) {windows[i]['window']}" for i in ids)


# ------------------------------------------------------------- reference assembly
JUDGES = ("sonnet5", "terra", "grok46")
STRICT2 = ("sonnet5", "terra")

FAMILY = {"LDL_C": "lipid", "ACR": "renal", "GLU": "glycaemic", "eGFR": "renal",
          "SBP": "BP", "HbA1c": "glycaemic", "DBP": "BP"}

RULE_DEFINITIONS = {
    "majority": ">=2 of 3 judges APPLIES (PRIMARY)",
    "unanimous": "3 of 3 judges APPLIES",
    "strict2": "sonnet5 AND terra APPLIES (the two non-Grok frontier seats; declared "
               "before any consumer read this gold and reported as a declared sensitivity)",
}


def _terminal_rows() -> dict:
    """Latest terminal row per request key from the judging cache."""
    rows = {}
    for line in JUDGMENTS.open():
        r = json.loads(line)
        rows[r["key"]] = r
    return rows


def _panel(rows: dict, action_key: str) -> dict:
    """Seat -> verdict for one (case, action); only rows the contract accepted count."""
    verd = {}
    for j in JUDGES:
        r = rows.get(f"{action_key}|{j}")
        if r and r["status"] == "ok":
            verd[j] = r["obj"]["verdict"]
    return verd


def assemble_gold() -> dict:
    """Build reference action sets from the recorded panel votes."""
    union = json.loads(UNION.read_text())
    cand = {f'{c["patient_id"]}|{c["param"]}|{c["value"]}': c
            for c in json.loads(CAND.read_text())["cases"]}
    rows = _terminal_rows()

    gold, verdict_counter, incomplete = [], Counter(), 0
    votes_by_pair = {j: {} for j in JUDGES}      # for pairwise kappa
    for case in union["cases"]:
        ck = case["case_key"]
        c = cand[ck]
        entry = {"patient_id": ck.split("|")[0], "param": case["param"],
                 "value": c["value"], "unit": c["unit"],
                 "family": FAMILY.get(case["param"], "other"),
                 "gold_actions": [], "gold_actions_by_rule":
                     {"majority": [], "unanimous": [], "strict2": []},
                 "judging_incomplete": False,
                 "proposed_actions": sorted(case["actions"])}
        for action in sorted(case["actions"]):
            ak = f"{ck}|{action}"
            verd = _panel(rows, ak)
            if len(verd) < len(JUDGES):
                entry["judging_incomplete"] = True
                incomplete += 1
                continue
            for j, v in verd.items():
                verdict_counter[v] += 1
                votes_by_pair[j][ak] = v
            applies = [j for j in JUDGES if verd[j] == "APPLIES"]
            if len(applies) >= 2:
                entry["gold_actions_by_rule"]["majority"].append(action)
            if len(applies) == 3:
                entry["gold_actions_by_rule"]["unanimous"].append(action)
            if all(j in applies for j in STRICT2):
                entry["gold_actions_by_rule"]["strict2"].append(action)
        entry["gold_actions"] = entry["gold_actions_by_rule"]["majority"]
        gold.append(entry)

    n_pairs = sum(len(c["actions"]) for c in union["cases"])
    kappa = {}
    for a, b in combinations(JUDGES, 2):
        keys = sorted(set(votes_by_pair[a]) & set(votes_by_pair[b]))
        po = sum(votes_by_pair[a][k] == votes_by_pair[b][k] for k in keys) / len(keys)
        ca, cb = Counter(votes_by_pair[a][k] for k in keys), Counter(votes_by_pair[b][k] for k in keys)
        pe = sum(ca[v] * cb[v] for v in set(ca) | set(cb)) / len(keys) ** 2
        kappa[f"{a}~{b}"] = round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0

    doc = {
        "protocol": "ml4h_2026_bedrock/m3",
        "source": {"union": str(UNION.relative_to(ROOT)),
                   "judgments": str(JUDGMENTS.relative_to(ROOT)),
                   "candidates": str(CAND.relative_to(ROOT))},
        "judges": {j: "Bedrock judging seat" for j in JUDGES},
        "primary_rule": "majority",
        "rule_definitions": RULE_DEFINITIONS,
        "n_cases": len(gold),
        "n_judged_pairs": n_pairs,
        "n_unjudged": incomplete,
        "n_gold_action_instances": sum(len(e["gold_actions"]) for e in gold),
        "n_gold_action_instances_by_rule": {
            r: sum(len(e["gold_actions_by_rule"][r]) for e in gold)
            for r in ("majority", "unanimous", "strict2")},
        "mean_gold_actions_per_case": round(
            sum(len(e["gold_actions"]) for e in gold) / len(gold), 4),
        "judge_applies_rate": {j: round(sum(
            1 for v in votes_by_pair[j].values() if v == "APPLIES")
            / max(1, len(votes_by_pair[j])), 4) for j in JUDGES},
        "judge_pairwise_kappa": kappa,
        "verdict_distribution": dict(verdict_counter),
        "dedup_merged_entries": union.get("dedup_merged_entries"),
        "single_proposer_union_cases": union.get("single_proposer_union_cases"),
        "gold": gold,
    }
    GOLD_OUT.parent.mkdir(parents=True, exist_ok=True)
    GOLD_OUT.write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: doc[k] for k in (
        "n_cases", "n_judged_pairs", "n_unjudged", "n_gold_action_instances",
        "n_gold_action_instances_by_rule", "judge_pairwise_kappa",
        "verdict_distribution")}, indent=1))
    print(f"wrote {GOLD_OUT.relative_to(ROOT)}")
    return doc


def write_votes() -> dict:
    """Per-(case, action) panel votes, deterministically translated from the same caches.
    contested = majority-not-unanimous in either direction; an incomplete panel never
    enters the ledger."""
    rows = _terminal_rows()
    union = json.loads(UNION.read_text())

    votes = []
    for case in union["cases"]:
        ck = case["case_key"]
        for action in sorted(case["actions"]):
            verd = _panel(rows, f"{ck}|{action}")
            if len(verd) < len(JUDGES):
                continue
            applies = sum(1 for v in verd.values() if v == "APPLIES")
            votes.append({"case_key": ck, "param": case["param"], "action": action,
                          "votes": verd, "majority_applies": applies >= 2,
                          "contested": applies in (1, 2)})

    doc = {"n": len(votes), "n_contested": sum(1 for v in votes if v["contested"]),
           "note": ("panel votes per judged (case, action); contested = "
                    "majority-not-unanimous in either direction; translated from the "
                    "Bedrock caches (latest terminal row per key governs); per-judge "
                    "rationales remain in c3_judgments.jsonl"),
           "votes": votes}
    VOTES_OUT.parent.mkdir(parents=True, exist_ok=True)
    VOTES_OUT.write_text(json.dumps(doc, indent=1))
    print(json.dumps({"n": doc["n"], "n_contested": doc["n_contested"]}, indent=1))
    print(f"wrote {VOTES_OUT.relative_to(ROOT)}")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="assemble the Dimension-3 reference answer set")
    ap.add_argument("--build", choices=["gold", "votes", "all"], default="all")
    args = ap.parse_args()
    if args.build in ("gold", "all"):
        assemble_gold()
    if args.build in ("votes", "all"):
        write_votes()


if __name__ == "__main__":
    main()
