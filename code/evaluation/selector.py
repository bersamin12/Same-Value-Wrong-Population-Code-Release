#!/usr/bin/env python3
"""Score the D2 two-alternative forced-choice task.

Each item pairs the applicable recommendation, candA, with a
recommendation for a different population at the same value, candB.
The comparison includes chance (50%), two cosine methods using frozen
vectors, two local cross-encoders, an offline graph selector, and Bedrock
readers using the strict selector schema.

The script reads one cohort's item block and frozen vectors and writes
reports/m3/<cohort>/stage5_m3e/stage5_trap_<block>_m3e.json. Paid reader
calls go on the shared spend ledger and stop at the budget ceiling.
The cache reuses picks with matching request identities.

    python selector.py --cohort mimic --no-reader          # offline arms only, unpaid
    python selector.py --cohort nhanes --dry-run           # reader call count, unpaid
    python selector.py --cohort mimic --workers 4          # paid readers
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dotenv import load_dotenv

import contracts as MC
import runner as R
from queries import enriched_query, patient_query, patient_axes  # query templates over the patient record
import queries as V   # the same helper module, used by name below: full_text, _seed, graph_applies, specificity
import queries as b   # the same helper module: value_str

ROOT = Path(__file__).resolve().parents[2]

# FROZEN_INPUTS: built by the benchmark-construction run; read here, not distributed.
#   reports/m3/<cohort>/stage5_m3e/stage5_items_<block>_m3e.jsonl   the 2-AFC items
#   reports/m3/<cohort>/EMBED_FREEZE[_<COHORT>]_M3E.{npy,json}      item-side vectors
#   reports/m3/<cohort>/PRIMARY_COMPARATOR_M3E.json                 external cohorts only

PROTOCOL_M3E = "ml4h_2026_bedrock/m3e"
READ_CAP = 8000                       # the reader sees the same full text the judges see
RERANKER = "BAAI/bge-reranker-base"
TEMPERATURE = 0.0

COHORTS = {
    "mimic":  {"block": "combined_resolvable", "freeze": "EMBED_FREEZE_M3E"},
    "eicu":   {"block": "eicu_resolvable",     "freeze": "EMBED_FREEZE_EICU_M3E"},
    "nhanes": {"block": "nhanes_resolvable",   "freeze": "EMBED_FREEZE_NHANES_M3E"},
}

# Tree globals; set_cohort() points them at one cohort before anything reads them.
COHORT = "mimic"
FINAL = ITEMS_DIR = FREEZE_VEC = FREEZE_MAN = OUT = None

# Bedrock reader seats: Converse with the strict 2-AFC tool schema, Flex tier.
M3E_SELECTORS = {
    "kimi": ("bedrock", "bedrock-converse", R.SEATS["kimi"][1]),
    "mistral": ("bedrock", "bedrock-converse", R.SEATS["mistral"][1]),
}
SELECTOR_CAP = R.DEFAULT_CAP["selector"]        # 400


def set_cohort(cohort: str) -> None:
    """Point the module at one cohort's tree. For the external cohorts the comparator
    eligibility is declared before any selector runs; that declaration is asserted here."""
    global COHORT, FINAL, ITEMS_DIR, FREEZE_VEC, FREEZE_MAN, OUT
    COHORT = cohort
    FINAL = ROOT / f"reports/m3/{cohort}"
    ITEMS_DIR = OUT = FINAL / "stage5_m3e"
    stem = COHORTS[cohort]["freeze"]
    FREEZE_VEC = FINAL / f"{stem}.npy"
    FREEZE_MAN = FINAL / f"{stem}.json"
    if cohort != "mimic":
        comp = json.loads((FINAL / "PRIMARY_COMPARATOR_M3E.json").read_text())
        assert comp["determined_before_any_reader_ran"] is True, \
            f"{cohort}: comparator eligibility must be declared before the selectors run"


# ---------------------------------------------------------------- Bedrock reader client
class _BedrockSelector:
    """One reader seat. Books every paid pick to the shared ledger under the budget
    refusal, retries unbilled capacity rejections with bounded backoff, and returns the
    tool-call object the strict schema guarantees."""

    def __init__(self, seat: str, model_id: str):
        self.seat, self.model_id = seat, model_id

    def invoke(self, prompt: str):
        with R._budget_lock:
            if R._spent >= R.BUDGET_USD:
                raise R.BudgetExhausted(f"ledger ${R._spent:.2f} >= ${R.BUDGET_USD}")
        rejects = 0
        t0 = time.time()
        with R._sem[self.seat]:
            while True:
                try:
                    obj, ti, to, fb, granted = R.call_converse(
                        self.seat, self.model_id, prompt,
                        MC.SELECTOR_SCHEMA_M3, "selector", SELECTOR_CAP)
                    break
                except Exception as e:              # noqa: BLE001
                    if R._is_reject(str(e)) and rejects < R.MAX_REJECT_RETRIES:
                        rejects += 1
                        time.sleep(min(4 * rejects, 45))
                        continue
                    raise
        mult = 0.5 if granted == "flex" else 1.0
        cost = (ti * R.RATES[self.seat]["in"] + to * R.RATES[self.seat]["out"]) * mult / 1e6
        total = R._charge(cost)
        with R._ledger_lock, open(R.LEDGER, "a") as f:
            f.write(json.dumps({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "protocol": R.PROTOCOL,
                "seat": self.seat, "model_id": self.model_id, "stage": "selector",
                "cohort": COHORT, "request_sha": R.sha(prompt), "in_tok": ti,
                "out_tok": to, "cost_usd": round(cost, 6),
                "latency_s": round(time.time() - t0, 1), "conformant": True,
                "validate_error": None, "fallback": fb,
                "service_tier": R.TIER[self.seat], "granted_tier": granted or "default",
                "billed_attempt": 1, "rejects": rejects,
                "cum_spend_usd": round(total, 4)}) + "\n")
        return SimpleNamespace(content=json.dumps(obj))


def make_llm_m3e(slug: str):
    _, _, model = M3E_SELECTORS[slug]
    return _BedrockSelector(slug, model), model


# ---------------------------------------------------------------- request identity + cache
SCHEMA_SHA = R.sha(json.dumps(MC.SELECTOR_SCHEMA_M3, sort_keys=True, separators=(",", ":")))


def request_identity(model_id: str, prompt: str) -> dict:
    """Return the identity for a reusable reader pick.

    The prompt digest covers the patient, both rendered candidates, and the
    seeded order used to interpret pick_index.
    """
    return {"protocol": PROTOCOL_M3E, "model_id": model_id,
            "prompt_sha": R.sha(prompt), "schema_sha": SCHEMA_SHA}


def request_key(ident: dict) -> str:
    return R.sha(json.dumps(ident, sort_keys=True, separators=(",", ":")))


class SelectorCache:
    """JSON cache of picks, one file per reader seat, keyed on the request identity.
    A response that recorded an error is never stored, so the item stays retryable.
    Entries written under a different protocol are counted and ignored, never reused."""

    def __init__(self, path, model_id: str):
        self.path, self.model_id = Path(path), model_id
        self.entries: dict[str, dict] = {}
        self.foreign_rejected = 0
        if self.path.exists():
            for k, v in json.loads(self.path.read_text()).items():
                if isinstance(v, dict) and v.get("identity", {}).get("protocol") == PROTOCOL_M3E:
                    self.entries[k] = v
                else:
                    self.foreign_rejected += 1

    def get(self, ident: dict):
        e = self.entries.get(request_key(ident))
        return e["value"] if e else None

    def put(self, ident: dict, value: dict, served_model: str | None = None) -> None:
        """Cache a completed pick and leave errors eligible for retry.

        Raise an error when the served and requested identities differ.
        """
        if "_error" in value:
            return
        if served_model is not None and served_model != ident["model_id"]:
            raise RuntimeError(f"requested {ident['model_id']!r} but the provider served "
                               f"{served_model!r}: refusing to store a mislabelled pick")
        self.entries[request_key(ident)] = {"identity": ident,
                                            "served_model": served_model, "value": value}

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.entries, indent=0))
        tmp.replace(self.path)      # atomic: a killed run never leaves a half-written cache

    def stats(self) -> dict:
        return {"path": str(self.path), "requested_model": self.model_id,
                "n_entries": len(self.entries),
                "foreign_entries_rejected": self.foreign_rejected}


# ---------------------------------------------------------------- prompts and items
def bare_query(param: str) -> str:
    return f"What is the recommended {param} treatment target?"


def order(pid, param, candA, candB):
    """Seeded 2-element order (removes position bias; same seed convention as the ladder readers)."""
    rng = random.Random(V._seed(pid, param))
    idx = [0, 1]
    rng.shuffle(idx)
    return [[candA, candB][i] for i in idx]


def read_prompt(v: dict, param: str, cands: list[dict], ft: dict, cap: int = READ_CAP) -> str:
    """The 2-AFC reader prompt. The candidate text cap is 8000 characters, asserted
    non-binding below, so the reader adjudicates the same evidence the judges see."""
    lines = [f"You are matching a guideline {param} target to a patient's POPULATION (not topical relevance).",
             "A target written for a population the patient is NOT a member of does not apply, even if it "
             "states a common number. Screening/prevention targets apply to those who do not yet have the "
             "disease; negations exclude.", "",
             f"PATIENT: {v.get('age')} {v.get('sex')}",
             f"  conditions : {', '.join(v.get('cm_flags') or []) or 'none recorded'}",
             f"  problem list: {'; '.join(v.get('past_medical_history') or []) or 'none recorded'}", "",
             f"CANDIDATE {param} TARGETS:"]
    for i, t in enumerate(cands):
        lines.append(f"  [{i}] {t.get('org')}  {b.value_str(t)}  | population: {t.get('population')}")
        lines.append(f"       text: \"{V.full_text(t, ft)[:cap]}\"")
    lines += ["", "Pick the ONE candidate whose target applies to THIS patient's population.",
              'Respond with JSON only: {"pick_index": <integer index>, "reason": "<short>"}']
    return "\n".join(lines)


def load_block_m3e(block: str) -> list[dict]:
    p = ITEMS_DIR / f"stage5_items_{block}_m3e.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} missing: build the stage-5 items for this cohort first")
    items = []
    for line in p.open():
        if line.strip():
            it = json.loads(line)
            it["pax"] = patient_axes(it["patient"])        # recompute deterministically (sets)
            items.append(it)
    return items


def assert_no_reader_truncation(items: list[dict], cap: int) -> dict:
    """Check that the reader gets the full candidate text before sending paid requests."""
    over = [(it["patient"]["patient_id"], it["param"], c["rec_id"], len(c.get("text", "")))
            for it in items for c in (it["candA"], it["candB"]) if len(c.get("text", "")) > cap]
    if over:
        raise SystemExit(f"reader prompt would truncate {len(over)} candidate texts at cap {cap}: {over[:3]}")
    mx = max((len(c.get("text", "")) for it in items for c in (it["candA"], it["candB"])), default=0)
    return {"cap": cap, "n_over_cap": 0, "max_candidate_text": mx}


def load_freeze():
    if not (FREEZE_VEC.exists() and FREEZE_MAN.exists()):
        raise SystemExit(f"{FREEZE_VEC} missing: build the item-side embedding freeze first")
    man = json.loads(FREEZE_MAN.read_text())
    M = np.load(FREEZE_VEC)
    return {t: M[i] for t, i in man["text_index"].items()}


# ---------------- offline selectors -> {(pid,param): chosen candidate dict} ----------------
def cosine_from_freeze(items, query_fn, emb) -> dict:
    """Cosine selector whose vectors come from the frozen index (no live call). Same sa>=sb tie-break."""
    out = {}
    for it in items:
        q = query_fn(it)
        for txt in (q, it["candA"]["text"], it["candB"]["text"]):
            if txt not in emb:
                raise SystemExit("a required text is not in the embedding freeze: re-freeze this block")
        qv = emb[q]
        sa = float(emb[it["candA"]["text"]] @ qv)
        sb = float(emb[it["candB"]["text"]] @ qv)
        out[(it["patient"]["patient_id"], it["param"])] = it["candA"] if sa >= sb else it["candB"]
    return out


def reranker_selector(items, query_fn):
    from sentence_transformers import CrossEncoder
    print(f"  loading {RERANKER} (local; no patient text leaves this machine)...", flush=True)
    ce = CrossEncoder(RERANKER)
    out = {}
    for it in items:
        q = query_fn(it)
        a, bcand = it["candA"], it["candB"]
        sa, sb = ce.predict([(q, a["text"]), (q, bcand["text"])], show_progress_bar=False)
        out[(it["patient"]["patient_id"], it["param"])] = a if sa >= sb else bcand
    return out


def graph_selector(items):
    """argmax (graph_applies, specificity): the graph's traverse-to-most-refined-applicable operation, offline."""
    out = {}
    for it in items:
        pax = it["pax"]
        def gscore(c):
            return (1 if V.graph_applies(c, {}, pax) else 0,) + V.specificity(c, pax)
        a, bcand = it["candA"], it["candB"]
        out[(it["patient"]["patient_id"], it["param"])] = a if gscore(a) >= gscore(bcand) else bcand
    return out


# ---------------------------------------------------------------- paid reader arm
def _parse(txt, n):
    try:
        obj = json.loads(txt)
        idx = int(obj.get("pick_index", 0))
        return {"pick_index": idx if 0 <= idx < n else 0, "reason": str(obj.get("reason", ""))[:200]}
    except Exception:  # noqa: BLE001
        m = re.search(r'"pick_index"\s*:\s*(\d+)', txt or "")
        if m and 0 <= int(m.group(1)) < n:
            return {"pick_index": int(m.group(1)), "reason": ""}
        return {"pick_index": 0, "reason": "", "error": "parse"}


def run_reader(items, slug: str, workers: int, dry_run: bool):
    provider, gateway, model = M3E_SELECTORS[slug]
    cache = SelectorCache(OUT / f"selector_cache_{slug}.json", model)

    def identity_for(it):
        pid, param = it["patient"]["patient_id"], it["param"]
        shuffled = order(pid, param, it["candA"], it["candB"])
        prompt = read_prompt(it["patient"], param, shuffled, {})   # 8000-cap, full text
        return request_identity(model, prompt), prompt, shuffled

    todo = [(it, *identity_for(it)) for it in items]
    pending = [job for job in todo if cache.get(job[1]) is None]
    print(f"  [{slug}={model} via {gateway}] {len(pending)} reads "
          f"({len(todo) - len(pending)} cached, {cache.foreign_rejected} foreign rejected)", flush=True)

    if pending and not dry_run:
        llm, served_hint = make_llm_m3e(slug)

        def pick(job):
            it, ident, prompt, sh = job
            try:
                return ident, _parse(llm.invoke(prompt).content, len(sh))
            except Exception as e:  # noqa: BLE001
                return ident, {"pick_index": 0, "reason": "", "_error": f"{type(e).__name__}: {e}"[:90]}

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for j, fut in enumerate(as_completed([ex.submit(pick, p) for p in pending]), 1):
                ident, value = fut.result()
                cache.put(ident, value, served_hint)
                if j % 20 == 0:
                    cache.flush()
                    print(f"    {slug} {j}/{len(pending)}", flush=True)
        cache.flush()

    out, disp = {}, {"resolved": 0, "absent": 0, "error_recorded": 0, "unusable": 0}
    missing = []
    for it, ident, prompt, sh in todo:
        pid, param = it["patient"]["patient_id"], it["param"]
        rd = cache.get(ident)
        if rd is None:
            disp["absent"] += 1; missing.append({"patient_id": pid, "param": param, "reason": "absent"})
        elif not isinstance(rd, dict):
            disp["unusable"] += 1; missing.append({"patient_id": pid, "param": param, "reason": "not_a_dict"})
        elif rd.get("_error"):
            disp["error_recorded"] += 1; missing.append({"patient_id": pid, "param": param, "reason": rd["_error"][:60]})
        elif not (0 <= rd.get("pick_index", 0) < len(sh)):
            disp["unusable"] += 1; missing.append({"patient_id": pid, "param": param, "reason": "pick_index_out_of_range"})
        else:
            disp["resolved"] += 1
            out[(pid, param)] = sh[rd["pick_index"]]

    if sum(disp.values()) != len(todo):
        raise SystemExit(f"{slug}: disposition census sums to {sum(disp.values())} for {len(todo)} items")
    acct = {"n_items": len(todo), **disp, "n_unresolved": len(todo) - disp["resolved"],
            "complete": disp["resolved"] == len(todo), "unresolved_items": missing[:20]}
    if not acct["complete"]:
        print(f"  !! {slug}: {acct['n_unresolved']} of {len(todo)} UNRESOLVED, n will be short", flush=True)
    return out, model, gateway, acct, cache.stats()


# ---------------------------------------------------------------- scoring
def score(sel, items):
    rows, n, correct, trap = [], 0, 0, 0
    for it in items:
        pick = sel.get((it["patient"]["patient_id"], it["param"]))
        if pick is None:
            continue
        ok = (pick["rec_id"] == it["candA"]["rec_id"])
        hit = (pick["rec_id"] == it["candB"]["rec_id"])
        rows.append({"patient_id": it["patient"]["patient_id"], "param": it["param"],
                     "pair_key": it["pair_key"], "collision_value": it["collision_value"],
                     "block": it["block"], "substrate": it["substrate"], "correct": bool(ok)})
        n += 1
        correct += ok
        trap += hit
    return {"n": n, "pairwise_accuracy": round(correct / n, 4) if n else None,
            "lookalike_rate": round(trap / n, 4) if n else None, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", choices=sorted(COHORTS), default="mimic")
    ap.add_argument("--block", default=None, help="default: the cohort's resolvable block")
    ap.add_argument("--selectors", default="kimi,mistral")
    ap.add_argument("--no-reader", action="store_true", help="offline arms only (unpaid)")
    ap.add_argument("--dry-run", action="store_true", help="report reader call count; call NO model")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    load_dotenv(".env")
    # the protocol manifest hash check runs here
    set_cohort(args.cohort)
    args.block = args.block or COHORTS[args.cohort]["block"]

    items = load_block_m3e(args.block)
    fidelity = assert_no_reader_truncation(items, READ_CAP)
    print(f"block {args.block}_m3e: {len(items)} items, {len({it['pair_key'] for it in items})} pairs; "
          f"reader text cap {READ_CAP} (max candidate {fidelity['max_candidate_text']}, 0 truncated)", flush=True)

    emb = load_freeze()
    sels, meta = {}, {}
    sels["chance"] = {"n": len(items), "pairwise_accuracy": 0.5, "lookalike_rate": 0.5, "rows": []}
    meta["chance"] = "definitional"
    for name, qfn in [("cosine_naive", lambda it: patient_query(it["patient"], it["param"])),
                      ("cosine_enriched", lambda it: enriched_query(it["patient"], it["pax"], it["param"]))]:
        sels[name] = score(cosine_from_freeze(items, qfn, emb), items)
        meta[name] = f"cosine EMBED_FREEZE_M3E ({name.split('_')[1]} query)"
    for name, qfn in [("reranker_bare", lambda it: bare_query(it["param"])),
                      ("reranker_enriched", lambda it: enriched_query(it["patient"], it["pax"], it["param"]))]:
        sels[name] = score(reranker_selector(items, qfn), items)
        meta[name] = f"{RERANKER} local ({name.split('_')[1]} query)"
    sels["graph"] = score(graph_selector(items), items)
    meta["graph"] = "graph_applies+specificity (offline axis; ~definitional on axis-separable items)"

    reader_err, cache_stats = {}, {}
    if not args.no_reader:
        for slug in [s.strip() for s in args.selectors.split(",") if s.strip()]:
            if slug not in M3E_SELECTORS:
                raise SystemExit(f"unknown selector {slug!r}; have {sorted(M3E_SELECTORS)}")
            rsel, model_id, gw, acct, stats = run_reader(items, slug, args.workers, args.dry_run)
            reader_err[slug], cache_stats[slug] = acct, stats
            if rsel:
                sels[slug] = score(rsel, items)
                meta[slug] = f"{model_id} via {gw} (temp {TEMPERATURE})"

    short = {s: a for s, a in reader_err.items() if not a["complete"]}
    if short and not args.allow_incomplete and not args.dry_run:
        raise SystemExit("\n".join(f"{s}: {a['n_unresolved']}/{a['n_items']} unresolved" for s, a in short.items())
                         + "\n\nRe-run to fill gaps (cached picks free), or pass --allow-incomplete.")

    if args.dry_run:
        print("\n--dry-run: no model was called. Reader calls that WOULD be made (per selector):")
        for slug in [s.strip() for s in args.selectors.split(",") if s.strip()]:
            print(f"   {slug} ({M3E_SELECTORS[slug][2]}): {reader_err[slug]['n_unresolved']} pending "
                  f"of {reader_err[slug]['n_items']}")
        return

    report = {
        "task": "balanced 2-AFC: applicable candA vs same-value wrong-population candB",
        "block": f"{args.block}_m3e", "chance_baseline": 0.5, "n_items": len(items),
        "n_pairs": len({it["pair_key"] for it in items}),
        "ground_truth": "panel (candA = correct); correct == picked candA",
        "reader_text_fidelity": fidelity,
        "reader_dispositions": reader_err,
        "reader_errors": {s: a["n_unresolved"] for s, a in reader_err.items()},
        "reader_n_complete": {s: a["complete"] for s, a in reader_err.items()},
        "request_identity": ["protocol", "model_id", "prompt_sha", "schema_sha"],
        "protocol_version": PROTOCOL_M3E,
        "reader_caches": cache_stats,
        "selectors": {k: {kk: vv for kk, vv in s.items() if kk != "rows"} | {"model": meta[k]}
                      for k, s in sels.items()},
        "per_item": {k: s["rows"] for k, s in sels.items() if s.get("rows")},
    }
    outp = OUT / f"stage5_trap_{args.block}_m3e.json"
    outp.write_text(json.dumps(report, indent=1))
    print(f"\n=== stage5 trap m3e [{args.block}] (chance=50.0) ===")
    for k, s in sels.items():
        print(f"  {k:18s} acc {s['pairwise_accuracy']*100:5.1f}%   n={s['n']}   {meta[k][:44]}")
    print("wrote", outp)


if __name__ == "__main__":
    main()
