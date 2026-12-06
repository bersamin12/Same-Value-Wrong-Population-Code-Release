#!/usr/bin/env python3
"""Assemble the C2 reference labels for a cohort from cached enriched judgments.

Read reports/m3/<cohort>/c2_judgments_enriched.jsonl. Re-render each packet
with the runner's enriched builder so warrant checks use the text the panel
saw. Parse each response with judge_surface.validate_c2_enriched, retaining
the care_setting_mismatch reason, and aggregate by panel majority.

Write one cache_<seat>.json per judge plus per_item.json, summary.json,
and gold_keys_{strict,resolvable}.json under
reports/m3/<cohort>/judged_gold_threshold_m3e/<substrate>_D/.

    python judged_gold.py --cohort mimic|eicu|nhanes
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

import runner as R      # noqa: E402  stage builders supply the validate closures

JUDGES = list(R.JUDGES)

# FROZEN_INPUTS: the queue/case files are benchmark-construction outputs, not distributed.
COHORTS = {
    "mimic": {
        "substrate": "mimic4",
        "src": "reports/m3/mimic/c2_judgments_enriched.jsonl",
        "out": "reports/m3/mimic/judged_gold_threshold_m3e/mimic4_D",
        "queue": "reports/mimic/benchmark/applicability_queue.jsonl",
        "queue_key": "patient_id",
        "stage": "stage_mimic_c2_enriched",
    },
    "eicu": {
        "substrate": "eicu",
        "src": "reports/m3/eicu/c2_judgments_enriched.jsonl",
        "out": "reports/m3/eicu/judged_gold_threshold_m3e/eicu_D",
        # eICU decisions key on case_id, which itself contains a '|' ("eicu|<hash>"),
        # so the decision key splits from the right.
        "queue": "reports/eicu/benchmark/applicability_cases.jsonl",
        "queue_key": "case_id",
        "stage": "stage_eicu_c2_enriched",
    },
    "nhanes": {
        "substrate": "nhanes",
        "src": "reports/m3/nhanes/c2_judgments_enriched.jsonl",
        "out": "reports/m3/nhanes/judged_gold_threshold_m3e/nhanes_D",
        "queue": "reports/nhanes/benchmark/applicability_cases.jsonl",
        "queue_key": "patient_id",
        "stage": "stage_nhanes_c2_enriched",
    },
}


def build(cohort: str) -> None:
    cfg = COHORTS[cohort]
    src, out = ROOT / cfg["src"], ROOT / cfg["out"]
    queue_path, qk = ROOT / cfg["queue"], cfg["queue_key"]

    rows = {}
    for line in src.open():
        r = json.loads(line)
        rows[r["key"]] = r                      # latest terminal row per key governs
    ok = {k: r for k, r in rows.items() if r["status"] == "ok"}

    queue = {}
    for line in queue_path.open():
        q = json.loads(line)
        queue[f'{q[qk]}|{q["correct"]["rec_id"]}|{q["foil"]["rec_id"]}'] = q
    n_expected = len(queue) * len(JUDGES)
    assert len(ok) == n_expected, f"{len(ok)} ok rows, expected {n_expected}"

    tasks = {}                                  # decision_key -> one task (validate closure)
    for t in getattr(R, cfg["stage"])():
        tasks.setdefault(t["meta"]["decision_key"], t)

    caches = {j: {} for j in JUDGES}
    per_item = {}
    for key, r in sorted(ok.items()):
        dk, seat = r["meta"]["decision_key"], r["seat"]
        record = tasks[dk]["validate"](r["obj"])    # same mapping incl. groundedness
        pid, crec, frec = dk.rsplit("|", 2)
        caches[seat][key] = {
            "identity": {"schema": "cache-identity/m3", "stage": "applicability_judge",
                         "provider": seat, "protocol": R.PROTOCOL,
                         "granted_tier": r.get("granted_tier"),
                         "components": {"patient_id": pid, "correct_rec_id": crec,
                                        "foil_rec_id": frec}},
            "value": record,
        }
        q = queue[dk]
        it = per_item.setdefault(dk, {
            "pair": [crec, frec], "param": q["param"],
            "value": q["correct"].get("value"),
            "predicate": [q["param"], q["correct"].get("comparator"),
                          q["correct"].get("value"), q["correct"].get("unit")],
            "A_basis": {}, "basis": {}, "action_distinguishable": {},
            "reasons": {}, "warrants": {}, "strict_votes": {}, "resolvable_votes": {}})
        it["A_basis"][seat] = record["A_basis"]
        it["basis"][seat] = record["basis"]
        it["action_distinguishable"][seat] = record["action_distinguishable"]
        it["reasons"][seat] = record["reason"]
        it["warrants"][seat] = {"A": record["A_warrant"], "B": record["B_warrant"],
                                "A_grounded": record["A_warrant_grounded"],
                                "B_grounded": record["B_warrant_grounded"]}
        it["strict_votes"][seat] = bool(record["strict"])
        it["resolvable_votes"][seat] = bool(record["resolvable"])

    strict_keys, resolvable_keys = [], []
    for dk, it in per_item.items():
        assert len(it["resolvable_votes"]) == len(JUDGES), f"incomplete panel for {dk}"
        it["strict"] = sum(it["strict_votes"].values()) >= 2        # panel majority
        it["resolvable"] = sum(it["resolvable_votes"].values()) >= 2
        it["inferable_sensitivity"] = False
        if it["strict"]:
            strict_keys.append(dk)
        if it["resolvable"]:
            resolvable_keys.append(dk)

    pairs = [(a, b) for i, a in enumerate(JUDGES) for b in JUDGES[i + 1:]]
    agree = {f"{a}~{b}": round(sum(
        per_item[dk]["resolvable_votes"][a] == per_item[dk]["resolvable_votes"][b]
        for dk in per_item) / len(per_item), 4) for a, b in pairs}
    summary = {
        "protocol_version": R.PROTOCOL, "substrate": cfg["substrate"], "config": "D",
        "panel": JUDGES, "queue_file": cfg["queue"],
        "judged": len(per_item), "strict": len(strict_keys),
        "resolvable": len(resolvable_keys),
        "per_judge": {j: {"resolvable": sum(per_item[dk]["resolvable_votes"][j]
                                            for dk in per_item),
                          "strict": sum(per_item[dk]["strict_votes"][j]
                                        for dk in per_item)} for j in JUDGES},
        "pairwise_agreement": agree,
        "rejection_reasons": dict(Counter(
            v for dk in per_item for v in per_item[dk]["reasons"].values())),
        "identity_schema": "cache-identity/m3",
        "prompt_version": "C2_PROMPT_M3_ENRICHED",
        "source": cfg["src"],
    }

    out.mkdir(parents=True, exist_ok=True)
    for j in JUDGES:
        (out / f"cache_{j}.json").write_text(json.dumps(caches[j], indent=1))
    (out / "per_item.json").write_text(json.dumps(per_item, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "gold_keys_strict.json").write_text(json.dumps(sorted(strict_keys), indent=1))
    (out / "gold_keys_resolvable.json").write_text(json.dumps(sorted(resolvable_keys), indent=1))
    print(json.dumps({"cohort": cohort, "judged": len(per_item),
                      "strict": len(strict_keys),
                      "resolvable": len(resolvable_keys),
                      "pairwise_agreement": agree}, indent=1))
    print(f"wrote {cfg['out']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="mimic", choices=sorted(COHORTS))
    build(ap.parse_args().cohort)


if __name__ == "__main__":
    main()
