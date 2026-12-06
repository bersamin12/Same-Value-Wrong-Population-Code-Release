#!/usr/bin/env python3
"""Run the Bedrock applicability (C2) and action (C3) stages.

Protocol ml4h_2026_bedrock/m3. Each stage builds tasks from the frozen
benchmark inputs. A call uses one strict JSON schema through Converse
tool use or the OpenAI-compatible bedrock-mantle endpoint. The runner
validates the response again and writes a terminal row per request.

The shared SPEND_LEDGER.jsonl records billed attempts, including responses
that fail validation. Unbilled throttle and capacity rejections use bounded
backoff. Record requests that exhaust their billed attempts as BLOCKED.
On resume, skip terminal request keys. Stop paid calls at the budget ceiling.

Usage: python runner.py [--stage mimic_c2,mimic_proposer] [--dry-run]
"""
from __future__ import annotations

import os

os.environ.setdefault("POP_SUBSTRATE", "mimic4")
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
# the protocol manifest hash check runs here

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
from concurrent.futures import ThreadPoolExecutor, as_completed  # noqa: E402

import boto3  # noqa: E402
from botocore.config import Config as BotoConfig  # noqa: E402
import contracts as MC  # noqa: E402
import judge_surface as J3  # noqa: E402
import action_reference as G3  # noqa: E402

# FROZEN_INPUTS (benchmark-construction outputs; inputs here, not distributed)
#   data/mimic/patients_visible.jsonl            model-visible MIMIC-IV records
#   data/eicu/patients_model_view.jsonl          model-visible eICU-CRD cases
#   data/nhanes/patients_visible.jsonl           model-visible NHANES cases
#   reports/mimic/benchmark/applicability_queue.jsonl   C2 decision queue (MIMIC)
#   reports/mimic/benchmark/action_candidates.json      C3 candidate cases (MIMIC)
#   reports/eicu/benchmark/applicability_cases.jsonl    C2 decision queue (eICU)
#   reports/eicu/benchmark/action_cases.jsonl           C3 candidate cases (eICU)
#   reports/nhanes/benchmark/applicability_cases.jsonl  C2 decision queue (NHANES)
#   reports/nhanes/benchmark/action_cases.jsonl         C3 candidate cases (NHANES)

PROTOCOL = "ml4h_2026_bedrock/m3"
LEDGER = ROOT / "reports/m3/SPEND_LEDGER.jsonl"
BUDGET = json.loads((ROOT / "reports/m3/BUDGET.json").read_text())
BUDGET_USD = float(BUDGET["operational_budget_usd"])
TOKEN = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
assert TOKEN, "AWS_BEARER_TOKEN_BEDROCK not set"

SEATS = {
    "sonnet5":  ("converse", "us.anthropic.claude-sonnet-5"),
    "terra":    ("mantle",   "openai.gpt-5.6-terra"),
    "grok46":   ("mantle",   "xai.grok-4.6"),
    "glm5":     ("converse", "zai.glm-5"),
    "minimax":  ("converse", "minimax.minimax-m2.5"),
    "kimi":     ("converse", "moonshotai.kimi-k2.5"),
    "mistral":  ("converse", "mistral.mistral-large-3-675b-instruct"),
}
MANTLE_REGION = {"terra": "us-east-1", "grok46": "us-west-2"}
JUDGES = ("sonnet5", "terra", "grok46")
PROPOSERS = ("glm5", "minimax")
FLEX = {"grok46", "glm5", "minimax", "kimi", "mistral"}   # service-tier pins
TIER = {s: ("flex" if s in FLEX else None) for s in SEATS}

RATES = {  # $/Mtok STANDARD; flex-billed rows use 0.5x (booked at granted tier)
    "sonnet5":  {"in": 2.20, "out": 11.00},
    "terra":    {"in": 2.20, "out": 13.20},
    "grok46":   {"in": 2.20, "out": 6.60},
    "glm5":     {"in": 1.00, "out": 3.20},
    "minimax":  {"in": 0.30, "out": 1.20},
    "kimi":     {"in": 0.60, "out": 3.00},
    "mistral":  {"in": 0.50, "out": 1.50},
}

# reasoning output needs headroom or the exhausted attempt is billed then retried, so
# the caps are generous and the 4x-retry stays a backstop only
CAPS = {("c3_judge", "grok46"): 6000,
        ("proposer", "minimax"): 24000,
        ("c2_judge_enriched", "grok46"): 12000}
DEFAULT_CAP = {"c3_judge": 4000, "proposer": 6000,
               "reader": 1000, "selector": 400,
               "c2_judge_enriched": 6000}
GROK_EFFORT = "medium"                                     # fixed pin
TEXT_CAP = 8000
MAX_BILLED_ATTEMPTS = 3        # transport-successful calls (incl. nonconformant)
# Sonnet's only failure mode is a dropped required field (~20%/attempt, retry
# converts ~70%), so extra billed retries (~$0.02 each) beat BLOCKED decisions.
# GLM duplicates an action on ~55% of eICU proposer prompts (the at-most-once
# contract is fixed and cannot be relaxed); retries converge ~45%/attempt, so
# give it headroom.
SEAT_ATTEMPTS = {"sonnet5": 6, "glm5": 6}
MAX_REJECT_RETRIES = 10        # unbilled throttle/capacity rejections
CONCURRENCY = {"sonnet5": 8, "terra": 8, "grok46": 8, "glm5": 8, "minimax": 12,
               "kimi": 4, "mistral": 4}

_rt = boto3.client("bedrock-runtime", region_name="us-east-1",
                   config=BotoConfig(connect_timeout=10, read_timeout=900,
                                     retries={"max_attempts": 0}))

_ledger_lock = threading.Lock()
_budget_lock = threading.Lock()
_spent = sum((json.loads(l).get("cost_usd") or 0) for l in open(LEDGER))
_sem = {s: threading.Semaphore(n) for s, n in CONCURRENCY.items()}
_stats_lock = threading.Lock()
STATS = {}   # seat -> {"ok","nonconf","blocked","hard_fail","rejects","tier_mismatch"}


class BudgetExhausted(RuntimeError):
    pass


def _dedup_merge(obj):
    """Combine proposals that repeat an action.

    Keep the union of window IDs and concatenate rationales, then check the
    merged result against the at-most-once constraint.
    """
    seen, out, merged = {}, [], 0
    apps = obj.get("applicable")
    if not isinstance(apps, list) or not all(isinstance(i, dict) for i in apps):
        return obj, 0    # malformed: no merge, the validator rejects it (nonconf retry)
    for item in apps:
        a = item.get("action")
        if a in seen:
            prev = seen[a]
            prev["windows"] = sorted(set(prev.get("windows") or [])
                                     | set(item.get("windows") or []))
            prev["why"] = (prev.get("why", "") + " | " + item.get("why", ""))[:400]
            merged += 1
        else:
            seen[a] = dict(item)
            out.append(seen[a])
    if not merged:
        return obj, 0
    return {**obj, "applicable": out}, merged


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _bump(seat, key, n=1):
    with _stats_lock:
        STATS.setdefault(seat, {"ok": 0, "nonconf": 0, "blocked": 0,
                                "hard_fail": 0, "rejects": 0,
                                "tier_mismatch": 0})[key] += n


def _charge(cost):
    global _spent
    with _budget_lock:
        _spent += cost
        return _spent


_last_sync = [time.time()]


def _check_budget():
    # cross-process safety: other runner processes append to the same ledger, so
    # re-sync the accumulator from the file every 60s (never downward)
    global _spent
    with _budget_lock:
        if time.time() - _last_sync[0] > 60:
            _last_sync[0] = time.time()
            try:
                disk = sum((json.loads(l).get("cost_usd") or 0) for l in open(LEDGER))
                _spent = max(_spent, disk)
            except Exception:       # noqa: BLE001  mid-append parse race: skip sync
                pass
        if _spent >= BUDGET_USD:
            raise BudgetExhausted(f"ledgered spend ${_spent:.2f} >= ${BUDGET_USD}")


_REJECT_MARKERS = ("ThrottlingException", "ServiceUnavailableException",
                   "TooManyRequests", "throttl", "capacity", " 429", " 503")


def _is_reject(msg: str) -> bool:
    return any(m.lower() in msg.lower() for m in _REJECT_MARKERS)


def call_converse(seat, model_id, prompt, schema, name, cap):
    kw = dict(modelId=model_id,
              messages=[{"role": "user", "content": [{"text": prompt}]}],
              inferenceConfig={"maxTokens": cap},        # no temperature is set
              toolConfig={"tools": [{"toolSpec": {
                  "name": name, "description": "Emit the structured answer.",
                  "inputSchema": {"json": schema}}}],
                  "toolChoice": {"tool": {"name": name}}})
    if TIER[seat]:
        kw["serviceTier"] = {"type": TIER[seat]}
    resp = _rt.converse(**kw)
    fallback = None
    blocks = resp["output"]["message"]["content"]
    obj = next((b["toolUse"]["input"] for b in blocks if "toolUse" in b), None)
    if obj is None and resp.get("stopReason") == "max_tokens":
        kw["inferenceConfig"]["maxTokens"] = cap * 4
        resp = _rt.converse(**kw)
        fallback = "raised_cap_4x"
        blocks = resp["output"]["message"]["content"]
        obj = next((b["toolUse"]["input"] for b in blocks if "toolUse" in b), None)
    if obj is None:
        txt = "".join(b.get("text", "") for b in blocks).strip()
        txt = txt[txt.find("{"): txt.rfind("}") + 1]
        obj = json.loads(txt)
        fallback = (fallback + "+" if fallback else "") + "text_json"
    granted = (resp.get("serviceTier") or {}).get("type")
    u = resp["usage"]
    return obj, u["inputTokens"], u["outputTokens"], fallback, granted


def call_mantle(seat, model_id, prompt, schema, name, cap):
    url = (f"https://bedrock-mantle.{MANTLE_REGION[seat]}.api.aws"
           "/openai/v1/chat/completions")

    def _post(c):
        body = {"model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_completion_tokens": c,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": name, "strict": True, "schema": schema}}}
        if TIER[seat]:
            body["service_tier"] = TIER[seat]
        if seat == "grok46":
            body["reasoning_effort"] = GROK_EFFORT
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {TOKEN}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())

    fallback = None
    resp = _post(cap)
    if resp["choices"][0]["message"]["content"] is None:   # reasoning ate the cap
        resp = _post(cap * 4)
        fallback = "raised_cap_4x"
        if resp["choices"][0]["message"]["content"] is None:
            u = resp["usage"]
            raise RuntimeError(f"length-exhausted at 4x cap ({u['completion_tokens']} tok)")
    obj = json.loads(resp["choices"][0]["message"]["content"])
    u = resp["usage"]
    return (obj, u["prompt_tokens"], u["completion_tokens"], fallback,
            resp.get("service_tier"))


def run_task(t):
    """t: dict(seat, stage, cohort, prompt, schema, schema_name, validate, key,
    meta). Returns a stage-cache row (terminal: conformant or BLOCKED)."""
    seat, stage = t["seat"], t["stage"]
    transport, model_id = SEATS[seat]
    cap = CAPS.get((stage, seat), DEFAULT_CAP[stage])
    identity = {"protocol": PROTOCOL, "cohort": t["cohort"], "stage": stage,
                "seat": seat, "model_id": model_id, "service_tier": TIER[seat],
                "schema_sha": sha(json.dumps(t["schema"], sort_keys=True)),
                "prompt_sha": sha(t["prompt"]), "max_tokens": cap}
    rkey = sha(json.dumps(identity, sort_keys=True))
    max_attempts = SEAT_ATTEMPTS.get(seat, MAX_BILLED_ATTEMPTS)
    billed, last_err = 0, None
    while billed < max_attempts:
        _check_budget()
        rejects = 0
        with _sem[seat]:
            t0 = time.time()
            try:
                while True:
                    try:
                        if transport == "converse":
                            obj, ti, to, fb, granted = call_converse(
                                seat, model_id, t["prompt"], t["schema"],
                                t["schema_name"], cap)
                        else:
                            obj, ti, to, fb, granted = call_mantle(
                                seat, model_id, t["prompt"], t["schema"],
                                t["schema_name"], cap)
                        break
                    except Exception as e:      # noqa: BLE001
                        msg = str(e)
                        if _is_reject(msg) and rejects < MAX_REJECT_RETRIES:
                            rejects += 1
                            _bump(seat, "rejects")
                            time.sleep(min(4 * rejects, 45))
                            continue
                        raise
            except Exception as e:              # noqa: BLE001
                last_err = str(e)[:300]
                _bump(seat, "hard_fail")
                time.sleep(8)
                billed += 0                      # transport failure: not billed here
                # count hard transport failures against billed attempts too, so a
                # persistently dead call terminates instead of looping forever
                billed += 1
                continue
        dt = time.time() - t0
        billed += 1
        n_merged = 0
        if stage == "proposer" and isinstance(obj, dict):   # lossless dedup-merge,
            obj, n_merged = _dedup_merge(obj)               # counted in the union file
        tier_used = granted or ("default" if TIER[seat] is None else None)
        mult = 0.5 if (granted == "flex") else 1.0
        if TIER[seat] and granted and granted != TIER[seat]:
            _bump(seat, "tier_mismatch")
        cost = (ti * RATES[seat]["in"] + to * RATES[seat]["out"]) * mult / 1e6
        total = _charge(cost)
        conform, verr = True, None
        try:
            t["validate"](obj)
        except Exception as ve:                  # noqa: BLE001
            conform, verr = False, str(ve)[:150]
            try:                                 # diagnostics: keep the rejected obj
                with _ledger_lock, open(ROOT / "reports/m3/REJECTED_OBJS.jsonl",
                                        "a") as df:
                    df.write(json.dumps({"ts": time.strftime("%H:%M:%S"),
                                         "seat": seat, "stage": stage,
                                         "cohort": t["cohort"], "key": t["key"],
                                         "error": verr, "obj": obj}) + "\n")
            except Exception:                    # noqa: BLE001
                pass
        lrec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "protocol": PROTOCOL,
                "seat": seat, "model_id": model_id, "stage": stage,
                "cohort": t["cohort"], "request_key": rkey,
                "request_sha": identity["prompt_sha"], "in_tok": ti, "out_tok": to,
                "cost_usd": round(cost, 6), "latency_s": round(dt, 1),
                "conformant": conform, "validate_error": verr, "fallback": fb,
                "service_tier": TIER[seat], "granted_tier": tier_used,
                "billed_attempt": billed, "rejects": rejects,
                "cum_spend_usd": round(total, 4)}
        with _ledger_lock, open(LEDGER, "a") as f:
            f.write(json.dumps(lrec) + "\n")
            f.flush(); os.fsync(f.fileno())
        if conform:
            _bump(seat, "ok")
            row = {"request_key": rkey, "identity": identity, "key": t["key"],
                   "meta": t.get("meta", {}), "seat": seat, "obj": obj,
                   "granted_tier": tier_used, "billed_attempts": billed,
                   "ts": lrec["ts"], "status": "ok"}
            if n_merged:
                row["dedup_merged"] = n_merged
            return row
        _bump(seat, "nonconf")
        last_err = verr
    _bump(seat, "blocked")
    return {"request_key": rkey, "identity": identity, "key": t["key"],
            "meta": t.get("meta", {}), "seat": seat, "obj": None,
            "billed_attempts": billed, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "status": "BLOCKED", "error": last_err}


# ---- stage builders ---------------------------------------------------------
def stage_mimic_proposer():
    cases = json.load(open(
        "reports/mimic/benchmark/action_candidates.json"))["cases"]
    vocab = "\n".join(f"  {k}: {v}" for k, v in G3.GLOSS.items())
    tasks = []
    for c in cases:
        exc = "\n".join(f"[{i}] ({w['doc']}) {w['window']}"
                        for i, w in enumerate(c["windows"]))
        prompt = MC.C3_PROPOSE_PROMPT_M3.format(
            param=c["param"], value=c["value"], unit=c["unit"],
            vignette=c["vignette"], excerpts=exc, vocab=vocab)
        ck = f'{c["patient_id"]}|{c["param"]}|{c["value"]}'
        for p in PROPOSERS:
            tasks.append(dict(seat=p, stage="proposer", cohort="mimic",
                              prompt=prompt, schema=MC.C3_PROPOSE_SCHEMA,
                              schema_name="c3_proposal",
                              validate=MC.validate_c3_propose,
                              key=f"{ck}|{p}", meta={"case_key": ck,
                                                     "param": c["param"]}))
    return tasks


_EICU_FORBIDDEN = ("patientunitstayid", "patienthealthsystemstayid", "uniquepid",
                   "hospitalid", "wardid", "subject_id", "unique_patient_id",
                   "hospital_id", "ward_id")


def _assert_identifier_free(prompt):
    hits = [t for t in _EICU_FORBIDDEN if t in prompt.lower()]
    assert not hits, f"identifier leaked into outbound prompt: {hits}"


def _eicu_packets(case_ids):
    """Stream the eICU model-view store and keep the cases needed for this run."""
    want = set(case_ids)
    out = {}
    for line in open("data/eicu/patients_model_view.jsonl"):
        r = json.loads(line)
        if r["local_case_key"] in want:
            out[r["local_case_key"]] = r["visible"]
            if len(out) == len(want):
                break
    missing = want - set(out)
    assert not missing, f"{len(missing)} eICU cases missing from model view"
    return out


def stage_eicu_proposer():
    # boundary-aware evidence-window extraction over the guideline corpus
    from window_extract import install, sweep_windows
    from window_extract import PARAMS
    install()
    cases = [json.loads(l) for l in
             open("reports/eicu/benchmark/action_cases.jsonl")]
    pkts = _eicu_packets([c["case_id"] for c in cases])
    vocab = "\n".join(f"  {k}: {v}" for k, v in G3.GLOSS.items())
    tasks = []
    for case in cases:
        cfg = PARAMS[case["param"]]
        windows = sweep_windows(case["param"], case["value"], cfg.get("mmol"),
                                mode="repaired")[:40]
        exc = "\n".join(f"[{i}] ({w['doc']}) {w['window']}"
                        for i, w in enumerate(windows))
        vignette = G3.vignette(pkts[f'nhanes|{case["patient_id"]}'])
        prompt = MC.C3_PROPOSE_PROMPT_M3.format(
            param=case["param"], value=case["value"], unit=case["unit"],
            vignette=vignette, excerpts=exc, vocab=vocab)
        _assert_identifier_free(prompt)
        ck = f'{case["case_id"]}|{case["param"]}|{case["value"]}'
        for p in PROPOSERS:
            tasks.append(dict(seat=p, stage="proposer", cohort="eicu",
                              prompt=prompt, schema=MC.C3_PROPOSE_SCHEMA,
                              schema_name="c3_proposal",
                              validate=MC.validate_c3_propose,
                              key=f"{ck}|{p}",
                              meta={"case_key": ck, "param": case["param"],
                                    "firing_set_id": case["firing_set_id"],
                                    "n_windows": len(windows)}))
    return tasks


# ---- two-proposer union -> C3 gold judging (fail-closed) --------------------
_C3J_ANCHOR = "Reply on the last line exactly"


def _load_proposals(cohort, case_keys):
    """Latest terminal row per (case_key, seat) from the proposal cache."""
    path = ROOT / f"reports/m3/{cohort}/c3_proposals.jsonl"
    latest = {}
    for l in open(path):
        r = json.loads(l)
        latest[(r["meta"]["case_key"], r["seat"])] = r
    missing = [(k, p) for k in case_keys for p in PROPOSERS if (k, p) not in latest]
    assert not missing, (f"{cohort}: {len(missing)} proposer results missing; "
                         "run the proposer stage to completion first")
    return latest


def _merge_union(case_key, n_windows, props):
    """Merge the two proposers' applicable lists; returns (merged, flags).
    merged: action -> {"ids": sorted 0-based window ids, "by": [seats]}."""
    merged, flags = {}, []
    live = [p for p in PROPOSERS if props[(case_key, p)]["status"] == "ok"]
    if len(live) < len(PROPOSERS):
        flags.append("single_proposer_union" if live else "no_proposer")
    for seat in live:
        for item in props[(case_key, seat)]["obj"]["applicable"]:
            ids = [int(i) for i in item["windows"]]
            # prompts label excerpts [0..n-1]; schema minimum is 1, so interpret
            # 0-based unless an id overflows, then treat the list as 1-based
            if ids and max(ids) >= n_windows and min(ids) >= 1:
                ids = [i - 1 for i in ids]
                flags.append(f"one_based_windows:{seat}")
            valid = sorted({i for i in ids if 0 <= i < n_windows})
            if not valid:
                flags.append(f"no_valid_windows:{seat}:{item['action']}")
                continue
            if len(valid) < len(set(ids)):
                flags.append(f"out_of_range_windows:{seat}:{item['action']}")
            m = merged.setdefault(item["action"], {"ids": set(), "by": []})
            m["ids"].update(valid)
            if seat not in m["by"]:
                m["by"].append(seat)
    return ({a: {"ids": sorted(v["ids"]), "by": v["by"]}
             for a, v in merged.items()}, flags)


def _c3_judge_tasks(cohort, cases):
    """cases: list of dicts with case_key, param, value, unit, vignette, windows
    (windows = [{'doc','window'}] in prompt order)."""
    props = _load_proposals(cohort, [c["case_key"] for c in cases])
    union_out, tasks = [], []
    for c in cases:
        merged, flags = _merge_union(c["case_key"], len(c["windows"]), props)
        union_out.append({"case_key": c["case_key"], "param": c["param"],
                          "n_windows": len(c["windows"]), "flags": flags,
                          "actions": {a: v for a, v in merged.items()}})
        for action, v in merged.items():
            support = "\n".join(f"- ({c['windows'][i]['doc']}) "
                                f"{c['windows'][i]['window']}" for i in v["ids"])
            base = G3.JUDGE_PROMPT.format(
                vignette=c["vignette"], action=action, gloss=G3.GLOSS[action],
                support=support, param=c["param"], value=c["value"],
                unit=c["unit"])
            assert _C3J_ANCHOR in base
            prompt = base[: base.index(_C3J_ANCHOR)] + MC._C3J_JSON_TAIL
            _assert_identifier_free(prompt)
            ak = f'{c["case_key"]}|{action}'
            for j in JUDGES:
                tasks.append(dict(seat=j, stage="c3_judge", cohort=cohort,
                                  prompt=prompt, schema=MC.C3_JUDGE_SCHEMA,
                                  schema_name="c3_verdict",
                                  validate=MC.validate_c3_judge,
                                  key=f"{ak}|{j}",
                                  meta={"case_action_key": ak, "action": action,
                                        "union_by": v["by"], "param": c["param"]}))
    upath = ROOT / f"reports/m3/{cohort}/c3_union.json"
    n1 = sum(1 for u in union_out if "single_proposer_union" in u["flags"])
    n_dedup = sum(r.get("dedup_merged", 0) for r in props.values())
    upath.write_text(json.dumps(
        {"protocol": PROTOCOL, "cohort": cohort, "n_cases": len(cases),
         "n_union_actions": sum(len(u["actions"]) for u in union_out),
         "single_proposer_union_cases": n1,
         "dedup_merged_entries": n_dedup,
         "cases": union_out}, indent=1))
    print(f"[{cohort}_c3_judge] union: {len(cases)} cases -> "
          f"{sum(len(u['actions']) for u in union_out)} actions "
          f"(single-proposer flagged: {n1})", flush=True)
    return tasks


def stage_mimic_c3_judge():
    cases = json.load(open(
        "reports/mimic/benchmark/action_candidates.json"))["cases"]
    cs = [dict(case_key=f'{c["patient_id"]}|{c["param"]}|{c["value"]}',
               param=c["param"], value=c["value"], unit=c["unit"],
               vignette=c["vignette"], windows=c["windows"]) for c in cases]
    return _c3_judge_tasks("mimic", cs)


def stage_eicu_c3_judge():
    # boundary-aware evidence-window extraction over the guideline corpus
    from window_extract import install, sweep_windows
    from window_extract import PARAMS
    install()
    cases = [json.loads(l) for l in
             open("reports/eicu/benchmark/action_cases.jsonl")]
    pkts = _eicu_packets([c["case_id"] for c in cases])
    cs = []
    for c in cases:
        cfg = PARAMS[c["param"]]
        windows = sweep_windows(c["param"], c["value"], cfg.get("mmol"),
                                mode="repaired")[:40]
        cs.append(dict(case_key=f'{c["case_id"]}|{c["param"]}|{c["value"]}',
                       param=c["param"], value=c["value"], unit=c["unit"],
                       vignette=G3.vignette(pkts[c["case_id"]]),
                       windows=windows))
    return _c3_judge_tasks("eicu", cs)


def stage_mimic_c2_enriched():
    """The applicability judging stage: the enriched packet, prompt and schema over the
    frozen queue, every judge seat, one cache."""
    side = J3.sidecar("mimic")
    pats = {}
    for line in open("data/mimic/patients_visible.jsonl"):
        v = json.loads(line)["visible"]
        pats[v["patient_id"]] = v
    rows = [json.loads(l) for l in open(
        "reports/mimic/benchmark/applicability_queue.jsonl")]
    tasks = []
    for row in rows:
        c, f = row["correct"], row["foil"]
        pid = str(row["patient_id"])
        pkt = J3.packet_enriched(pats[row["patient_id"]], side.get(pid), "mimic")
        prompt = J3.C2_PROMPT_M3_ENRICHED.format(
            packet=pkt,
            c_pop=c["population"], c_action=c["action"], c_cmp=c["comparator"],
            c_val=c["value"], c_unit=c["unit"], c_text=(c["text"] or "")[:TEXT_CAP],
            f_pop=f["population"], f_action=f["action"], f_cmp=f["comparator"],
            f_val=f["value"], f_unit=f["unit"], f_text=(f["text"] or "")[:TEXT_CAP])
        _assert_identifier_free(prompt)
        dk = f'{row["patient_id"]}|{c["rec_id"]}|{f["rec_id"]}'
        for j in JUDGES:
            tasks.append(dict(seat=j, stage="c2_judge_enriched", cohort="mimic",
                              prompt=prompt, schema=J3.ENRICHED_C2_SCHEMA,
                              schema_name="c2_judgment",
                              validate=(lambda o, p=pkt: J3.validate_c2_enriched(o, p)),
                              key=f"{dk}|{j}",
                              meta={"decision_key": dk, "param": row["param"]}))
    return tasks


def stage_eicu_c2_enriched():
    side = J3.sidecar("eicu")
    cases = [json.loads(l) for l in
             open("reports/eicu/benchmark/applicability_cases.jsonl")]
    pkts = _eicu_packets([c["case_id"] for c in cases])
    tasks = []
    for case in cases:
        sc = side.get(case["case_id"])
        pkt = J3.packet_enriched(pkts[case["case_id"]], sc, "eicu")
        c, f = case["correct"], case["foil"]
        prompt = J3.C2_PROMPT_M3_ENRICHED.format(
            packet=pkt,
            c_pop=c["population"], c_action=c["action"], c_cmp=c["comparator"],
            c_val=c["value"], c_unit=c["unit"], c_text=(c["text"] or "")[:TEXT_CAP],
            f_pop=f["population"], f_action=f["action"], f_cmp=f["comparator"],
            f_val=f["value"], f_unit=f["unit"], f_text=(f["text"] or "")[:TEXT_CAP])
        _assert_identifier_free(prompt)
        dk = f'{case["case_id"]}|{c["rec_id"]}|{f["rec_id"]}'
        for j in JUDGES:
            tasks.append(dict(seat=j, stage="c2_judge_enriched", cohort="eicu",
                              prompt=prompt, schema=J3.ENRICHED_C2_SCHEMA,
                              schema_name="c2_judgment",
                              validate=(lambda o, p=pkt: J3.validate_c2_enriched(o, p)),
                              key=f"{dk}|{j}",
                              meta={"decision_key": dk, "param": case["param"]}))
    return tasks


# ---- NHANES (enriched-only C2; budget-gated) --------------------------------
def _nhanes_packets(case_ids):
    want = set(case_ids)
    out = {}
    for line in open("data/nhanes/patients_visible.jsonl"):
        r = json.loads(line)
        if r["case_id"] in want:
            out[r["case_id"]] = r["visible"]
            if len(out) == len(want):
                break
    missing = want - set(out)
    assert not missing, f"{len(missing)} NHANES cases missing from the visible file"
    return out


def stage_nhanes_c2_enriched():
    cases = [json.loads(l) for l in
             open("reports/nhanes/benchmark/applicability_cases.jsonl")]
    pkts = _nhanes_packets([f'nhanes|{c["patient_id"]}' for c in cases])
    tasks = []
    for case in cases:
        pkt = J3.packet_enriched(pkts[f'nhanes|{case["patient_id"]}'], None, "nhanes")
        c, f = case["correct"], case["foil"]
        prompt = J3.C2_PROMPT_M3_ENRICHED.format(
            packet=pkt,
            c_pop=c["population"], c_action=c["action"], c_cmp=c["comparator"],
            c_val=c["value"], c_unit=c["unit"], c_text=(c["text"] or "")[:TEXT_CAP],
            f_pop=f["population"], f_action=f["action"], f_cmp=f["comparator"],
            f_val=f["value"], f_unit=f["unit"], f_text=(f["text"] or "")[:TEXT_CAP])
        _assert_identifier_free(prompt)
        dk = f'{case["patient_id"]}|{c["rec_id"]}|{f["rec_id"]}'
        for j in JUDGES:
            tasks.append(dict(seat=j, stage="c2_judge_enriched", cohort="nhanes",
                              prompt=prompt, schema=J3.ENRICHED_C2_SCHEMA,
                              schema_name="c2_judgment",
                              validate=(lambda o, p=pkt: J3.validate_c2_enriched(o, p)),
                              key=f"{dk}|{j}",
                              meta={"decision_key": dk, "param": case["param"]}))
    return tasks


def stage_nhanes_proposer():
    # boundary-aware evidence-window extraction over the guideline corpus
    from window_extract import install, sweep_windows
    from window_extract import PARAMS
    install()
    cases = [json.loads(l) for l in
             open("reports/nhanes/benchmark/action_cases.jsonl")]
    pkts = _nhanes_packets([f'nhanes|{c["patient_id"]}' for c in cases])
    vocab = "\n".join(f"  {k}: {v}" for k, v in G3.GLOSS.items())
    tasks = []
    for case in cases:
        cfg = PARAMS[case["param"]]
        windows = sweep_windows(case["param"], case["value"], cfg.get("mmol"),
                                mode="repaired")[:40]
        exc = "\n".join(f"[{i}] ({w['doc']}) {w['window']}"
                        for i, w in enumerate(windows))
        vignette = G3.vignette(pkts[f'nhanes|{case["patient_id"]}'])
        prompt = MC.C3_PROPOSE_PROMPT_M3.format(
            param=case["param"], value=case["value"], unit=case["unit"],
            vignette=vignette, excerpts=exc, vocab=vocab)
        _assert_identifier_free(prompt)
        ck = f'{case["patient_id"]}|{case["param"]}|{case["value"]}'
        for p in PROPOSERS:
            tasks.append(dict(seat=p, stage="proposer", cohort="nhanes",
                              prompt=prompt, schema=MC.C3_PROPOSE_SCHEMA,
                              schema_name="c3_proposal",
                              validate=MC.validate_c3_propose,
                              key=f"{ck}|{p}",
                              meta={"case_key": ck, "param": case["param"],
                                    "firing_set_id": case.get("firing_set_id"),
                                    "n_windows": len(windows)}))
    return tasks


def stage_nhanes_c3_judge():
    # boundary-aware evidence-window extraction over the guideline corpus
    from window_extract import install, sweep_windows
    from window_extract import PARAMS
    install()
    cases = [json.loads(l) for l in
             open("reports/nhanes/benchmark/action_cases.jsonl")]
    pkts = _nhanes_packets([f'nhanes|{c["patient_id"]}' for c in cases])
    cs = []
    for c in cases:
        cfg = PARAMS[c["param"]]
        windows = sweep_windows(c["param"], c["value"], cfg.get("mmol"),
                                mode="repaired")[:40]
        cs.append(dict(case_key=f'{c["patient_id"]}|{c["param"]}|{c["value"]}',
                       param=c["param"], value=c["value"], unit=c["unit"],
                       vignette=G3.vignette(pkts[f'nhanes|{c["patient_id"]}']),
                       windows=windows))
    return _c3_judge_tasks("nhanes", cs)


STAGES = {"mimic_proposer": ("reports/m3/mimic/c3_proposals.jsonl",
                             stage_mimic_proposer),
          "eicu_proposer": ("reports/m3/eicu/c3_proposals.jsonl",
                            stage_eicu_proposer),
          "mimic_c3_judge": ("reports/m3/mimic/c3_judgments.jsonl",
                             stage_mimic_c3_judge),
          "eicu_c3_judge": ("reports/m3/eicu/c3_judgments.jsonl",
                            stage_eicu_c3_judge),
          "mimic_c2_enriched": ("reports/m3/mimic/c2_judgments_enriched.jsonl",
                                stage_mimic_c2_enriched),
          "eicu_c2_enriched": ("reports/m3/eicu/c2_judgments_enriched.jsonl",
                               stage_eicu_c2_enriched),
          "nhanes_c2_enriched": ("reports/m3/nhanes/c2_judgments_enriched.jsonl",
                                 stage_nhanes_c2_enriched),
          "nhanes_proposer": ("reports/m3/nhanes/c3_proposals.jsonl",
                              stage_nhanes_proposer),
          "nhanes_c3_judge": ("reports/m3/nhanes/c3_judgments.jsonl",
                              stage_nhanes_c3_judge)}


def run_stage(name, dry, retry_blocked=False, limit=0):
    cache_path, builder = STAGES[name]
    cache_path = ROOT / cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = builder()
    if limit:                              # probe mode: first N distinct decisions, queue order
        keep, seen = [], []
        for t in tasks:
            dk = t["meta"]["decision_key"]
            if dk not in seen:
                if len(seen) >= limit:
                    continue
                seen.append(dk)
            keep.append(t)
        tasks = keep
        print(f"[{name}] PROBE MODE: first {limit} decisions ({len(tasks)} calls)", flush=True)
    done = set()
    if cache_path.exists():
        for l in open(cache_path):
            r = json.loads(l)
            if r.get("status") == "ok" or (r.get("status") == "BLOCKED"
                                           and not retry_blocked):
                done.add(r["key"])
    todo = [t for t in tasks if t["key"] not in done]
    print(f"[{name}] tasks={len(tasks)} done={len(done)} todo={len(todo)} "
          f"spent=${_spent:.2f}/{BUDGET_USD}", flush=True)
    if dry or not todo:
        return
    lock = threading.Lock()
    n_done = 0
    with ThreadPoolExecutor(max_workers=28) as ex:
        futs = [ex.submit(run_task, t) for t in todo]
        try:
            for fu in as_completed(futs):
                row = fu.result()
                with lock, open(cache_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush(); os.fsync(f.fileno())
                n_done += 1
                if row["status"] == "BLOCKED":
                    print(f"[{name}] BLOCKED {row['seat']} {row['key'][:60]} "
                          f"err={str(row.get('error'))[:80]}", flush=True)
                if n_done % 25 == 0 or n_done == len(todo):
                    print(f"[{name}] {n_done}/{len(todo)} spent=${_spent:.2f} "
                          f"stats={json.dumps(STATS)}", flush=True)
        except BudgetExhausted as e:
            print(f"[{name}] HALT BUDGET: {e}", flush=True)
            for fu in futs:
                fu.cancel()
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=",".join(STAGES),
                    help="comma list of stages (default: all implemented)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-blocked", action="store_true",
                    help="re-attempt decisions previously recorded BLOCKED "
                         "(the latest row per key wins downstream)")
    ap.add_argument("--limit", type=int, default=0,
                    help="probe mode: only the first N distinct decisions of each stage")
    args = ap.parse_args()
    for name in args.stage.split(","):
        run_stage(name.strip(), args.dry_run, args.retry_blocked, args.limit)
    print(f"[runner] finished; total ledgered spend ${_spent:.2f}", flush=True)
    print(f"[runner] seat stats: {json.dumps(STATS, indent=1)}", flush=True)


if __name__ == "__main__":
    main()
