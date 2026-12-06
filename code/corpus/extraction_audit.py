#!/usr/bin/env python3
"""Audit a sample of the numeric assertions extracted by DeepSeek.

Gemini checks retained assertions for topic, kind, and action support. It
also checks a sample of recommendations whose extraction returned no
assertions. Using a different model family gives a second assessment of
extraction fidelity.

The script reads reports/pop_numeric_assertions.json and the extractor
cache. It writes rates with Wilson intervals and per-item verdicts to
reports/extraction_audit.json.

    python extraction_audit.py --n-kept 40 --n-empty 20 --seed 0
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Gemini client: returns prose, and the verdict is parsed from the last `KEY: label` line of the reply
import gemini_client as gemini

SRC = Path("reports/pop_numeric_assertions.json")
CACHE_GLOB = "reports/pop_numeric_assertions_cache_*_think.json"
OUT = Path("reports/extraction_audit.json")


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


KEPT_PROMPT = """You are auditing one row extracted from a clinical practice guideline recommendation.

SOURCE RECOMMENDATION:
{text}

EXTRACTED ROW:
  parameter : {parameter_verbatim}
  comparator: {comparator}
  value     : {value} {unit_verbatim}
  interval  : {interval_verbatim}
  kind      : {kind}      (target=treat-to / threshold=triggers action / dose / eligibility=selects who / interval=cadence)
  action    : {action}

Answer THREE things, each on its own line, based ONLY on the source text.
1. ONTOPIC: yes if this is a genuine numeric assertion a clinician ACTS ON (a threshold, target, dose,
   eligibility cut-off or monitoring cadence). no if the number is descriptive -- a trial result,
   prevalence, survival estimate, evidence grade, citation, imaging modality or bare count.
2. KIND_OK: yes if the `kind` label is correct for this assertion, else no.
3. ACTION_OK: yes if the `action` is supported by the recommendation (or the row correctly fires no
   action), else no.

Format EXACTLY:
ONTOPIC: <yes|no>
KIND_OK: <yes|no>
ACTION_OK: <yes|no>
RATIONALE: <one sentence>
"""

EMPTY_PROMPT = """You are auditing a clinical practice guideline recommendation that an extractor decided
contains NO numeric clinical assertion a clinician acts on.

RECOMMENDATION:
{text}

Does it in fact state at least one numeric assertion a clinician acts on -- a threshold, treatment
target, drug dose, numeric eligibility cut-off (e.g. an age), or a monitoring cadence with a number?
Descriptive numbers (trial results, prevalence, evidence grades, citations, counts) do NOT count.

Format EXACTLY:
MISSED: <yes|no>
RATIONALE: <one sentence; if yes, name the assertion>
"""


def judge(prompt: str, labels_keys):
    try:
        txt = gemini.call(prompt)
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)[:120]}
    out = {}
    for key in labels_keys:
        out[key.lower()] = gemini.parse_verdict(txt, ["yes", "no"], keywords=(key,))  # lower: rate() reads lower
    out["rationale"] = gemini.extract_rationale(txt)[:200] if hasattr(gemini, "extract_rationale") else ""
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-kept", type=int, default=40)
    ap.add_argument("--n-empty", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data = json.loads(SRC.read_text())
    kept = data["assertions"]
    rng = random.Random(args.seed)
    kept_sample = rng.sample(kept, min(args.n_kept, len(kept)))

    # Use the full recommendation. The stored text is capped at 400 characters,
    # which can hide an assertion that already passed the verbatim check.
    import numeric_assertions as B
    by_id = {r["rec_id"]: r for r in B.candidate_recs()}
    full_text = {rid: (r["text"] or "") for rid, r in by_id.items()}

    # empty-list recs: reconstruct from the cache (recs called whose assertion list came back empty)
    caches = sorted(Path(".").glob(CACHE_GLOB))
    empty_recs = []
    if caches:
        cache = json.loads(caches[-1].read_text())
        empty_ids = [rid for rid, o in cache.items() if not (o.get("assertions") or [])]
        empty_recs = [by_id[i] for i in empty_ids if i in by_id]
    empty_sample = rng.sample(empty_recs, min(args.n_empty, len(empty_recs))) if empty_recs else []

    print(f"judging {len(kept_sample)} kept assertions + {len(empty_sample)} skipped recs via "
          f"{gemini.DEFAULT_MODEL}", flush=True)

    kept_res, empty_res = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for a in kept_sample:
            p = KEPT_PROMPT.format(text=full_text.get(a["rec_id"], a.get("text") or "")[:6000],
                                   **{k: a.get(k) or "" for k in ("parameter_verbatim", "comparator",
                                      "value", "unit_verbatim", "interval_verbatim", "kind", "action")})
            futs[ex.submit(judge, p, ("ONTOPIC", "KIND_OK", "ACTION_OK"))] = ("kept", a)
        for r in empty_sample:
            p = EMPTY_PROMPT.format(text=(r.get("text") or "")[:1600])
            futs[ex.submit(judge, p, ("MISSED",))] = ("empty", r)
        for fut in as_completed(futs):
            tag, item = futs[fut]
            v = fut.result()
            (kept_res if tag == "kept" else empty_res).append({"item": item, "verdict": v})

    def rate(res, key, want):
        ok = [r for r in res if "_error" not in r["verdict"]]
        hit = sum(1 for r in ok if r["verdict"].get(key) == want)
        p, lo, hi = wilson(hit, len(ok))
        return hit, len(ok), p, lo, hi

    print("\n=== LLM-JUDGED EXTRACTION AUDIT (independent judge) ===")
    for label, key, want in [("off-topic (ONTOPIC=no)", "ontopic", "no"),
                             ("kind INCORRECT (KIND_OK=no)", "kind_ok", "no"),
                             ("action UNSUPPORTED (ACTION_OK=no)", "action_ok", "no")]:
        hit, n, p, lo, hi = rate(kept_res, key, want)
        flag = "  <-- ACCEPTANCE GATE" if key == "ontopic" else ""
        print(f"  {label:34s} {hit}/{n} = {p:.1%}  95% CI [{lo:.1%},{hi:.1%}]{flag}")
    mh, mn, mp, mlo, mhi = rate(empty_res, "missed", "yes")
    print(f"  {'MISSED in skipped recs':34s} {mh}/{mn} = {mp:.1%}  95% CI [{mlo:.1%},{mhi:.1%}]")

    OUT.write_text(json.dumps({
        "judge": gemini.DEFAULT_MODEL,
        "off_topic": rate(kept_res, "ontopic", "no")[:3],
        "kind_incorrect": rate(kept_res, "kind_ok", "no")[:3],
        "action_unsupported": rate(kept_res, "action_ok", "no")[:3],
        "missed_in_skipped": rate(empty_res, "missed", "yes")[:3],
        "kept_detail": [{"param": r["item"].get("parameter_verbatim"), "kind": r["item"].get("kind"),
                         "verdict": r["verdict"]} for r in kept_res],
        "empty_detail": [{"text": (r["item"].get("text") or "")[:160], "verdict": r["verdict"]}
                         for r in empty_res],
        "note": "Acceptance gate: off-topic < 20-25%. Judge is Gemini, "
                "independent of the DeepSeek extractor. Sample-with-CI, not a frozen gold gate.",
    }, indent=1))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
