#!/usr/bin/env python3
"""Extract every numeric assertion from each eligible recommendation.

One recommendation can contain several assertions that together describe
a single rule. assertion_group_id groups the conjuncts, depends_on records
the conditions each assertion needs, shared_action_group identifies
assertions for the same action, and is_primary marks the primary assertion.
These fields describe the source. Assemble the conjunctions in Stage B
(pop_rule_assembly.py) before evaluating whether a rule fires.

The extractor also captures numeric population and eligibility conditions
and monitoring intervals. Downstream code gives population parameters a
pop: prefix to distinguish them from labs. Intervals are excluded from the
Task 3 action-coverage denominator.

The validation checks value, population, action_verbatim, and
interval_verbatim against the source recommendation for every list item.
The script reads the guideline graph and the response cache and writes
kept assertions and census counts to reports/pop_numeric_assertions.json.

    DS_GATEWAY=direct ASSERT_LIMIT=25 python numeric_assertions.py
    python numeric_assertions.py --dry     # candidate census, no calls
    DS_GATEWAY=direct python numeric_assertions.py   # full run
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import graph_retrieval as gr  # evaluation/graph_retrieval.py
from phase0_targets import COMPARATOR, NUMBER
from pop_gate_recall import CLINICAL_UNITS, DOSE_UNITS, NUM_UNIT, population_gate

OUT = Path("reports/pop_numeric_assertions.json")
MAX_CHARS = 8000
WORKERS = int(os.environ.get("ASSERT_WORKERS", "8"))
LIMIT = int(os.environ.get("ASSERT_LIMIT", "0"))
THINKING = os.environ.get("ASSERT_THINKING", "") not in ("", "0", "false")

# Record which documents informed the prompt or error analysis so a later
# learned evaluation can hold them out. Without this file, all are marked untouched.
PROMPT_DEV_FILE = Path("reports/pop_numeric_assertions_prompt_dev_docs.json")

ACTIONS = ["treat_to_target", "start_or_initiate", "stop_or_avoid", "adjust_dose", "refer",
           "monitor_or_repeat", "screen_or_diagnose", "eligibility_criterion", "other", "none"]

# Each list entry is one numeric assertion. An empty list means the
# recommendation contains none.
_ITEM = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["target", "threshold", "dose", "eligibility", "interval"],
                 "description":
                 "'target' = a value to treat TO. 'threshold' = a value that TRIGGERS an action when "
                 "crossed. 'dose' = an amount of a drug. 'eligibility' = a numeric criterion that SELECTS "
                 "who the recommendation applies to (age, disease duration, time since an event, a risk "
                 "score), without itself prescribing the action. 'interval' = a monitoring / repeat "
                 "cadence (put the cadence in interval_verbatim)."},
        "parameter_verbatim": {"type": "string", "description":
                               "what is measured or selected on, COPIED VERBATIM as the guideline names "
                               "it ('LVEF', 'eGFR', 'age', 'time since symptom onset'). For kind='dose' "
                               "this is the DRUG name. For kind='interval' it is the test being repeated "
                               "('lipid profile'). '' if none."},
        "comparator": {"type": "string", "enum": ["<", "<=", ">", ">=", "range", "approx", "=", "none"]},
        "value": {"type": "string", "description":
                  "the numeric value COPIED VERBATIM, without the unit ('130/80', '7.0', '65', '55-60'). "
                  "For kind='interval' this may be '' (the number lives in interval_verbatim). '' if none."},
        "unit_verbatim": {"type": "string", "description": "the unit as written ('mmHg', '%', 'years', "
                          "'mg'). '' if the text states none."},
        "interval_verbatim": {"type": "string", "description":
                              "for kind='interval' ONLY: the cadence phrase COPIED VERBATIM ('every 3 "
                              "years', 'annually', 'every 3-6 months'). '' otherwise."},
        "action": {"type": "string", "enum": ACTIONS, "description":
                   "what the clinician DOES when this assertion holds. 'eligibility_criterion' when the "
                   "numeric only selects who is considered."},
        "action_verbatim": {"type": "string", "description":
                            "the phrase stating the action, COPIED VERBATIM ('should be discontinued'). "
                            "'' if none."},
        "population": {"type": "string", "description":
                       "the population phrase COPIED VERBATIM, or '' if the text names none."},
        "assertion_id": {"type": "string", "description":
                         "a short id UNIQUE within this recommendation ('a1', 'a2', ...)."},
        "assertion_group_id": {"type": "string", "description":
                               "SAME id for every assertion that together forms ONE conjunctive rule "
                               "(a condition, its threshold and its cadence share a group); a different "
                               "id for an independent rule in the same recommendation."},
        "depends_on": {"type": "array", "items": {"type": "string"}, "description":
                       "assertion_ids this assertion is CONDITIONED ON. The interval and the action in "
                       "'screen every 3y if LDL<100 in adults >=65' depend_on the age and the LDL items."},
        "shared_action_group": {"type": "string", "description":
                                "a label shared by assertions that fire the SAME clinical action, so the "
                                "action is counted once. '' if this assertion fires no action."},
        "is_primary": {"type": "boolean", "description":
                       "true for the ONE assertion the recommendation is chiefly about."},
    },
    "required": ["kind", "parameter_verbatim", "comparator", "value", "unit_verbatim",
                 "interval_verbatim", "action", "action_verbatim", "population",
                 "assertion_id", "assertion_group_id", "depends_on", "shared_action_group", "is_primary"],
}

SCHEMA = {"type": "object",
          "properties": {"assertions": {"type": "array", "items": _ITEM}},
          "required": ["assertions"]}

PROMPT = """You are reading ONE recommendation from a clinical practice guideline.

Extract EVERY distinct numeric clinical assertion it states -- not just the main one. Return them as a
list. If the recommendation states no numeric assertion at all, return an empty list.

A numeric assertion is (parameter, comparator, value) or an eligibility/interval numeric, paired with an
ACTION. The kinds, all in scope:
  - target      : a value to treat TO.            "aim for LDL-C below 1.8 mmol/L"
  - threshold   : a value that triggers an action. "stop metformin if eGFR falls below 30"
  - dose        : an amount of a drug.            "halve the dose when eGFR is 30-45"  (parameter = drug)
  - eligibility : a numeric that SELECTS who the recommendation applies to, without itself prescribing
                  the action.                      "in adults aged 65 years or older" -> parameter="age",
                  value="65"; "within 48 hours of symptom onset" -> parameter="time since symptom onset"
  - interval    : a monitoring / repeat cadence.  "recheck HbA1c every 3 months" -> interval_verbatim=
                  "every 3 months", parameter="HbA1c"

PRESERVE CONJUNCTIONS -- this is the most important rule. Many recommendations are ONE rule with several
numeric parts joined by AND. Do NOT pretend each part fires on its own. Give every part of one rule the
SAME assertion_group_id, set depends_on to the ids of the conditions a part depends on, and give the
parts that trigger the same clinical action the SAME shared_action_group.

WORKED EXAMPLE. "In adults aged 65 years or older, screen with a lipid profile every 3 years if LDL-C is
below 100 mg/dL." -> three assertions, ALL group_id "g1", shared_action_group "screen":
  a1 kind=eligibility parameter="age" comparator=">=" value="65" unit="years" depends_on=[]
  a2 kind=threshold   parameter="LDL-C" comparator="<" value="100" unit="mg/dL" depends_on=[]
  a3 kind=interval    parameter="lipid profile" interval_verbatim="every 3 years"
     action=monitor_or_repeat depends_on=["a1","a2"] is_primary=true

REJECT numbers no one acts on: a trial result, a prevalence or incidence figure, a survival estimate, an
evidence grade ("Level 1B", "(2C)"), a class of recommendation, a citation or year, an imaging modality
("2D echocardiography"), a drug class ("SGLT2 inhibitor", "GLP-1 RA"), an enumeration ("type 2 diabetes").

RULES
- `value`, `population`, `action_verbatim`, `interval_verbatim` and `parameter_verbatim` are COPIED
  VERBATIM from the text. Do not convert units, round, or expand abbreviations.
- assertion_id is unique within THIS recommendation ("a1", "a2", ...). Mark exactly one is_primary=true.

RECOMMENDATION ({org}):
{text}
"""


def _slug() -> str:
    try:
        # thin client wrapper around the vendor SDK; reads its key from the environment
        import deepseek_client as dsc
        gw = dsc.gateway()
    except Exception:  # noqa: BLE001
        gw = "xx"
    return gw + ("_think" if THINKING else "")


CACHE = Path(f"reports/pop_numeric_assertions_cache_{_slug()}.json")


def make_backend():
    # thin client wrappers around the vendor SDK; read their key from the environment
    import llm_backends
    import deepseek_client as dsc
    from dotenv import load_dotenv
    load_dotenv(".env")
    client = dsc.make_deepseek_chat(temperature=0, json_mode=True, thinking=THINKING)
    return llm_backends.make_backend("deepseek", deepseek_client=client, schema_first=True)


def candidate_recs() -> list[dict]:
    """Return recommendations with a number and a unit or comparator, or with
    population or time-related language. Include previously extracted
    recommendations so the model can find secondary assertions.
    """
    driver = gr.get_driver()
    with driver.session() as s:
        rows = s.run(
            "MATCH (g:Guideline)-[:HAS_RECOMMENDATION]->(r:Recommendation) "
            "RETURN DISTINCT r.id AS rec_id, r.text AS text, g.source_document AS doc, "
            "       g.organization AS org, g.year AS year"
        ).data()
    driver.close()

    cmp_re, num_re = re.compile(COMPARATOR, re.I), re.compile(NUMBER)
    units = CLINICAL_UNITS | DOSE_UNITS
    out = []
    for r in rows:
        t = r.get("text") or ""
        if not num_re.search(t):
            continue
        in_numeric_gate = bool(cmp_re.search(t)) or bool(
            {u.strip().rstrip(".").lower() for u in NUM_UNIT.findall(t)} & units)
        if in_numeric_gate or population_gate(t):
            out.append(r)
    return out


def _norm(s: str) -> str:
    s = (s or "").lower().replace("≥", ">=").replace("≤", "<=").replace("–", "-")
    return re.sub(r"\s+", "", s)


# A named cadence carries no digit but IS a duration ("annually" -> P1Y, "quarterly" -> P3M), so it forms
# a valid collision key; only a vague cadence ("regularly", "periodically") has no key and is voided.
NAMED_CADENCE = re.compile(
    r"\b(?:dai?ly|weekly|fortnightly|monthly|quarterly|bi-?annual(?:ly)?|semi-?annual(?:ly)?|"
    r"annual(?:ly)?|yearly|biennial(?:ly)?)\b", re.I)


def item_void(it: dict, text: str) -> str | None:
    """Validate one extracted assertion against its source.

    Count parameter and unit spelling differences without rejecting the item.
    Intervals carry their number in interval_verbatim. Other value-bearing
    kinds must have a numeric value.
    """
    t = _norm(text)
    for field in ("value", "population", "action_verbatim", "interval_verbatim"):
        v = it.get(field) or ""
        if v and _norm(v) not in t:
            return f"{field}_not_verbatim"
    if not (it.get("parameter_verbatim") or "").strip():
        return "empty_parameter"           # no parameter -> no collision key, no normalisable name
    if it.get("kind") == "interval":
        iv = (it.get("interval_verbatim") or "").strip()
        if not iv:
            return "empty_interval"
        if not (re.search(r"\d", iv + (it.get("value") or "")) or NAMED_CADENCE.search(iv)):
            return "interval_vague"        # "regularly"/"periodically" -> no duration key
        return None
    val = (it.get("value") or "").strip()
    if not val:
        return "empty_value"
    if not re.search(r"\d", val):
        return "value_non_numeric"         # qualitative threshold ("the normal range") -> no numeric key
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="candidate census only, no LLM calls")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    recs = candidate_recs()
    docs = {r["doc"] for r in recs}
    print(f"gate candidates {len(recs)} over {len(docs)} documents")
    if args.dry:
        by_org = collections.Counter(r["org"] for r in recs)
        print("candidates by organization:", dict(by_org.most_common(12)))
        return

    if LIMIT:
        recs = recs[:LIMIT]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [r for r in recs if r["rec_id"] not in cache]
    print(f"this run: {len(recs)} | cached {len(recs)-len(todo)} | to call {len(todo)} | "
          f"cache {CACHE.name} | thinking={'ON' if THINKING else 'off'}", flush=True)

    if todo:
        backend = make_backend()
        n_trunc = 0

        def one(r):
            text = r["text"] or ""
            tr = len(text) > MAX_CHARS
            p = PROMPT.format(org=r.get("org") or "unknown", text=text[:MAX_CHARS])
            try:
                out = backend.generate(p, SCHEMA)
                if not isinstance(out.get("assertions"), list):
                    out = {"assertions": []}
                out["_truncated"] = tr
                return r["rec_id"], out
            except Exception as e:  # noqa: BLE001
                return r["rec_id"], {"_error": f"{type(e).__name__}: {e}"[:200]}

        done, errs = 0, collections.Counter()
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for fut in as_completed([ex.submit(one, r) for r in todo]):
                rid, out = fut.result()
                if "_error" not in out:
                    cache[rid] = out
                    n_trunc += bool(out.get("_truncated"))
                else:
                    errs[out["_error"][:60]] += 1
                done += 1
                if done % 25 == 0:
                    CACHE.write_text(json.dumps(cache))
                    print(f"  {done}/{len(todo)}", flush=True)
        CACHE.write_text(json.dumps(cache))
        print(f"  truncated at {MAX_CHARS} chars: {n_trunc}")
        if errs:
            print(f"  ERRORS (not cached): {sum(errs.values())}  {dict(errs.most_common(5))}")

    # ---------------- assemble + per-item gate ----------------
    prompt_dev = set(json.loads(PROMPT_DEV_FILE.read_text())) if PROMPT_DEV_FILE.exists() else set()
    by_id = {r["rec_id"]: r for r in recs}
    kept, voided = [], collections.Counter()
    nonverbatim = collections.Counter()
    empty_recs = 0            # recs whose assertion list came back empty
    n_items_seen = 0
    for rid, out in cache.items():
        r = by_id.get(rid)
        if r is None:
            continue
        items = out.get("assertions") or []
        if not items:
            empty_recs += 1
            continue
        text = r["text"] or ""
        t = _norm(text)
        for it in items:
            n_items_seen += 1
            void = item_void(it, text)
            if void:
                voided[void] += 1
                continue
            for f in ("parameter_verbatim", "unit_verbatim"):
                v = it.get(f) or ""
                if v and _norm(v) not in t:
                    nonverbatim[f] += 1
            kept.append({
                "rec_id": rid, "recommendation_id": rid, "doc": r["doc"], "org": r.get("org"),
                "doc_provenance": "prompt_dev" if r["doc"] in prompt_dev else "untouched",
                "text": text[:400],
                **{k: it.get(k) for k in (
                    "kind", "parameter_verbatim", "comparator", "value", "unit_verbatim",
                    "interval_verbatim", "action", "action_verbatim", "population",
                    "assertion_id", "assertion_group_id", "depends_on", "shared_action_group",
                    "is_primary")}})

    n_called = len([1 for r in recs if r["rec_id"] in cache])
    act = collections.Counter(k["action"] for k in kept)
    kind = collections.Counter(k["kind"] for k in kept)
    param = collections.Counter((k["parameter_verbatim"] or "").strip().lower() for k in kept)
    kept_docs = {k["doc"] for k in kept}
    multi = sum(1 for rid, out in cache.items()
                if by_id.get(rid) and len(out.get("assertions") or []) > 1)

    print(f"\n=== NUMERIC-ASSERTION RESULT (n_called={n_called}) ===")
    print(f"  empty assertion list (no numeric): {empty_recs}  ({empty_recs/max(1,n_called):.1%} of calls)")
    print(f"  recs returning >1 assertion       : {multi}")
    print(f"  atomic assertions seen            : {n_items_seen}")
    print(f"  voided (per-item verbatim)        : {sum(voided.values())}  {dict(voided)}")
    print(f"  KEPT atomic assertions            : {len(kept)}  over {len(kept_docs)} documents")
    print(f"  non-verbatim (counted, not voided): {dict(nonverbatim)}")
    print(f"\n  kind : {dict(kind)}")
    print(f"  distinct parameter_verbatim strings: {len(param)}")
    print(f"  top parameters: {dict(param.most_common(15))}")
    print("\n  ACTION DISTRIBUTION")
    for a, c in act.most_common():
        print(f"    {a:22s} {c:5d}  {c/max(1,len(kept)):6.1%}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "gateway_slug": _slug(), "thinking": THINKING,
        "n_gate_candidates": len(by_id), "n_gate_documents": len(docs),
        "n_called": n_called, "n_empty_recs": empty_recs, "n_multi_assertion_recs": multi,
        "n_items_seen": n_items_seen, "voided": dict(voided),
        "nonverbatim_counted_not_voided": dict(nonverbatim), "n_kept": len(kept),
        "n_kept_documents": len(kept_docs), "kind": dict(kind), "action": dict(act),
        "parameter_vocabulary": dict(param.most_common()),
        "note": "ATOMIC EXTRACTION LAYER -- assertions carry linkage (assertion_group_id/depends_on/"
                "shared_action_group) and MUST NOT be treated as independently-firing predicates until "
                "Stage B (pop_rule_assembly.py) assembles conjunctions. parameter_verbatim is FREE TEXT; "
                "run pop_normalize_parameters.py before collision groups. Intervals are quarantined from "
                "the Task-3 denominator. Candidates are not yield.",
        "assertions": kept}, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
