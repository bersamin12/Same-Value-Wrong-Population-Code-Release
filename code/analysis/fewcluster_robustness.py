#!/usr/bin/env python3
"""Check the primary action-coverage result with 29 firing-set clusters.

The main comparison is hash_index minus reranked on firing-set macro action
F1. The main estimate uses 29 clusters and the sensitivity rows in
TASK3_MULTIPLICITY_M3.json use 27 to 30. Inference can be liberal with this
few clusters (Cameron and Miller 2015), so the script runs two checks.

* Drop each cluster in turn and compute a new point estimate and percentile
  interval for the other 28. Report the range of estimates and count the
  intervals that exclude zero.
* Independently flip the signs of the 29 cluster means and compare the
  observed mean with the two-sided randomization distribution. The test
  assumes the cluster signs are exchangeable under the null.

Both checks use 10,000 draws and seed 20260728. The script reads the cached
per-case F1 scores and firing sets. It checks the primary estimate, interval,
and cluster count against the frozen values and records the result.
The output, reports/m3/mimic/sensitivity/FEWCLUSTER_ROBUSTNESS_M3.json,
feeds the macros in paper/generated_rev_fewcluster.tex.

    python fewcluster_robustness.py
"""
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# INPUTS (results of the evaluation run; read here, not distributed)
#   reports/m3/mimic/r2/pop_fair_completeness_m3_kimi.json   per-case arm F1s and firing sets
OUT = ROOT / "reports/m3/mimic/sensitivity/FEWCLUSTER_ROBUSTNESS_M3.json"

B, SEED = 10_000, 20260728
A, BARM = "hash_index", "reranked"   # the declared primary contrast


def fkey(firing_set):
    fs = firing_set or []
    return "|".join(sorted(fs))


def boot_ci(vals: np.ndarray, B, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    est = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(B)])
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": round(float(vals.mean()), 4), "ci_lo": round(float(lo), 4),
            "ci_hi": round(float(hi), 4), "n_groups": len(vals),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def main():
    kimi = json.loads((ROOT / "reports/m3/mimic/r2/pop_fair_completeness_m3_kimi.json").read_text())
    assert kimi["scope"] == "recommendation" and kimi["gold_rule"] == "primary"
    per_case = kimi["per_case"]

    g = collections.defaultdict(list)
    for c in per_case:
        pa, pb = c["vs_extractable"].get(A), c["vs_extractable"].get(BARM)
        if pa and pb:
            g[fkey(c.get("firing_set"))].append(pa["f1"] - pb["f1"])
    group_deltas = {k: float(np.mean(v)) for k, v in g.items()}
    keys = sorted(group_deltas)
    vals = np.array([group_deltas[k] for k in keys])

    full_ci = boot_ci(vals, B, SEED)
    ref = {"point": 0.2347, "ci_lo": 0.1531, "ci_hi": 0.3161, "n_groups": 29}
    reproduction_ok = (full_ci["point"] == ref["point"] and full_ci["n_groups"] == ref["n_groups"]
                        and abs(full_ci["ci_lo"] - ref["ci_lo"]) < 0.01
                        and abs(full_ci["ci_hi"] - ref["ci_hi"]) < 0.01)

    # (a) leave-one-cluster-out
    loco_rows = []
    for i, dropped_key in enumerate(keys):
        remaining = np.array([group_deltas[k] for k in keys if k != dropped_key])
        ci = boot_ci(remaining, B, SEED)
        loco_rows.append({"dropped_cluster_index": i, "dropped_cluster_delta": round(group_deltas[dropped_key], 4),
                           "point_without_it": ci["point"], "ci_lo": ci["ci_lo"], "ci_hi": ci["ci_hi"],
                           "excludes_zero": ci["excludes_zero"]})
    loco_points = [r["point_without_it"] for r in loco_rows]
    n_loco_excludes_zero = sum(1 for r in loco_rows if r["excludes_zero"])

    # (b) sign-flip / Fisher randomization test
    rng = np.random.default_rng(SEED)
    n = len(vals)
    signs = rng.choice([-1.0, 1.0], size=(B, n))
    perm_means = (signs * vals[None, :]).mean(axis=1)
    observed = vals.mean()
    p_two_sided = float(np.mean(np.abs(perm_means) >= abs(observed)))

    out = {
        "generated_by": "code/analysis/fewcluster_robustness.py",
        "purpose": "few-cluster (n_groups=29) robustness for the primary action-coverage contrast (hash_index-reranked)",
        "reproduction_check": {"computed": full_ci, "manifest_reference": ref, "reproduces_frozen_primary": reproduction_ok},
        "leave_one_cluster_out": {
            "n_clusters": len(keys),
            "point_range": [round(min(loco_points), 4), round(max(loco_points), 4)],
            "n_loco_cis_excluding_zero": n_loco_excludes_zero,
            "n_loco_total": len(loco_rows),
            "worst_case_ci": min(loco_rows, key=lambda r: r["ci_lo"]),
            "note": "point estimate and CI-excludes-zero status recomputed after dropping EACH of the 29 firing-set clusters in turn, one at a time; B=10000 bootstrap, seed=20260728 on the remaining 28 each time."
        },
        "sign_flip_randomization_test": {
            "n_clusters": n, "B": B, "seed": SEED,
            "observed_mean_delta": round(float(observed), 4),
            "two_sided_p": round(p_two_sided, 4),
            "note": "H0: each cluster's true hash_index-reranked delta is 0, so its sign is exchangeable under random +-1 flips. Does not rely on bootstrap asymptotics or cluster count for validity (Cameron & Miller 2015 randomization-inference recommendation for few-cluster settings)."
        },
        "per_cluster_deltas": [{"cluster_key_16": k[:16], "n_case_members": len(g[k]), "mean_delta": round(group_deltas[k], 4)} for k in keys],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("WROTE", OUT.relative_to(ROOT))
    print(json.dumps({k: v for k, v in out.items() if k != "per_cluster_deltas"}, indent=2))


if __name__ == "__main__":
    main()
