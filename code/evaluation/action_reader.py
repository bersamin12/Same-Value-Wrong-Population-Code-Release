#!/usr/bin/env python3
"""Measure D3 action coverage across seven retrieval arms with a shared reader.

Each arm supplies different excerpts for the same patient vignette.
The Bedrock reader (Kimi K2.5, temperature 0, strict JSON) picks from eight
action labels. We compute set precision, recall, and F1 against gold_text,
the frozen reference, and gold_extractable, the subset covered by the
value-keyed extraction at the patient's value.

The run reads the frozen reference and vignettes, local query and
recommendation vectors, and cross-encoder cache. It writes a JSON report
under reports/m3/mimic/r2 and records paid calls in the spend ledger.

    python action_reader.py probe        # 5 cases x 7 arms, conformance gate
    python action_reader.py run          # full run, gated on the probe
"""
from __future__ import annotations

import argparse
import collections
import faulthandler
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
from dotenv import load_dotenv

faulthandler.register(signal.SIGUSR1, all_threads=True)   # stack dump on USR1, never death

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("NEO4J_URI", "bolt://localhost:7688")

load_dotenv(".env")

# the protocol manifest hash check runs here

import graph_retrieval as gr          # noqa: E402  Neo4j driver, dense channel, substrate fingerprint
import action_reference as G          # noqa: E402  action vocabulary, gloss, crossing predicate
import runner as R                    # noqa: E402  Bedrock transport + ledger + budget refusal
import contracts as MC                # noqa: E402  strict output schemas

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/m3/mimic/pop_fair_gold_m3.json       action reference, per case
#   reports/mimic/benchmark/action_candidates.json   candidate cases and their vignettes
#   reports/m3/mimic/sweep/query_embed_cache_m3_local.json   local vignette query vectors
#   reports/m3/mimic/sweep/rerank_scores_m3.json  cross-encoder (query, passage) scores
#   reports/m3/embed_local/corpus_recs_local.npz  dense recommendation side-car vectors
M3 = ROOT / "reports/m3/mimic"
BENCH = ROOT / "reports/mimic/benchmark"
EMB_LOCAL = ROOT / "reports/m3/embed_local"
R2DIR = M3 / "r2"
GOLD_F = M3 / "pop_fair_gold_m3.json"
CAND_F = BENCH / "action_candidates.json"
QCACHE = M3 / "sweep/query_embed_cache_m3_local.json"
RERANK_CACHE = M3 / "sweep/rerank_scores_m3.json"
CORPUS_RECS_NPZ = EMB_LOCAL / "corpus_recs_local.npz"
READER_CACHE = R2DIR / "reader_cache_m3_kimi.json"
FREEZE = R2DIR / "R2_M3_FREEZE.json"
PROBE_P = R2DIR / "PROBE_R2_KIMI.json"
OUT = R2DIR / "pop_fair_completeness_m3_kimi.json"

SEAT = "kimi"
TRANSPORT, MODEL_ID = R.SEATS[SEAT]            # ("converse", "moonshotai.kimi-k2.5")
READER_IDENTITY = f"bedrock/{MODEL_ID}/flex/temp0/json"
READER_CAP = R.DEFAULT_CAP["reader"]           # 1000 output tokens for the reader stage
EXCERPT_CAP = 2000                             # chars per rendered excerpt; part of the cache identity
PROBE_N = 5

# convert a corpus threshold (value in node_unit) into the patient's unit for the param
UNIT_CONV = {  # (param, node_unit_regex) -> multiplier applied to node value to reach patient unit
    ("LDL_C", r"mmol/l"): 38.67, ("LDL_C", r"mg/dl"): 1.0,
    ("ACR", r"mg/mmol"): 8.84, ("ACR", r"mg/g"): 1.0,
    ("eGFR", r"ml/min"): 1.0, ("HbA1c", r"%"): 1.0,
    ("SBP", r"mm\s?hg"): 1.0, ("DBP", r"mm\s?hg"): 1.0,
    ("GLU", r"mmol/l"): 18.016, ("GLU", r"mg/dl"): 1.0,
    ("TG", r"mmol/l"): 88.57, ("TG", r"mg/dl"): 1.0,
    ("LVEF", r"%"): 1.0,
}
# Parameters whose number is unambiguous in clinical context, so an UNSTATED unit may be trusted.
UNIT_AGNOSTIC = ("eGFR", "HbA1c", "SBP", "DBP", "LVEF")

READER_PROMPT = """You are advising on ONE patient. Below are excerpts retrieved from clinical guidelines.
List which ACTIONS the guidelines direct FOR THIS PATIENT — an action counts only if the excerpt's threshold is
actually crossed by the patient's values AND the patient matches the population it addresses.

PATIENT
{vignette}

RETRIEVED EXCERPTS
{excerpts}

ACTION VOCABULARY (choose only from these keys):
{vocab}

Return JSON {{"applicable": [<action keys that apply to THIS patient>]}}. Empty list if none apply."""

READER_SCHEMA = {"type": "object", "properties": {"applicable": {"type": "array",
                 "items": {"type": "string", "enum": list(G.ACTIONS)}}}, "required": ["applicable"]}


# ── value parsing: scalar resolution, the unit-correction rule, the value-parse rule ────
class Interval(NamedTuple):
    lo: float
    hi: float
    lo_strict: bool
    hi_strict: bool


_NUM = r"\d{1,4}(?:\.\d+)?"
_SCALAR4 = re.compile(rf"\s*({_NUM})\s*$")
# "a-b", "a-b" with en/em dash, "a to b", "a to <b", "a to <=b"; bounds may each carry a
# % suffix ("41%-49%", "6.5% to <8.0%")
_INTERVAL = re.compile(
    rf"^\s*({_NUM})\s*%?\s*(?:-|\u2013|\u2014|to)\s*(<|\u2264|<=)?\s*({_NUM})\s*%?\s*$")
# "160/100" on an SBP or DBP row -> that parameter's own component (each component is
# tested against its own bound; the graph stores SBP and DBP separately)
_BP_COMPOSITE = re.compile(rf"^\s*({_NUM})\s*/\s*({_NUM})\s*$")
_LEAD_COMP = re.compile(r"^\s*(?:<=|>=|[<>≤≥=])\s*")
_PAREN = re.compile(r"\([^)]*\)")
_UNIT_SUFFIX = re.compile(
    r"\s*(%|mm\s?hg|mg/dl|mmol/l|mmol/mol|mg/g|mg/mmol|ml/min(?:/1\.73\s*m?2?)?)\s*$",
    re.IGNORECASE)

_DIR_LOW = ("<", "<=", "≤", "less than", "below", "up to", "no more than")
_DIR_HIGH = (">", ">=", "≥", "greater than", "above", "at least")


def _to_patient_unit_base(param, value_str, node_unit):
    """Corpus threshold -> patient-unit float; None if not a clean scalar."""
    m = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*", str(value_str) or "")
    if not m:
        return None
    v = float(m.group(1))
    nu = (node_unit or "").lower()
    for (p, ure), mult in UNIT_CONV.items():
        if p == param and re.search(ure, nu):
            return v * mult
    return v if param in UNIT_AGNOSTIC else None  # unknown unit: trust only unit-agnostic params


def _to_patient_unit_scalar(param, value_str, node_unit):
    """The unit-correction rule. HbA1c is unit-agnostic, so a `48 mmol/mol` corpus threshold
    would otherwise be read as `48%`. The affine converts it: % = 0.09148 * mmol_per_mol + 2.152
    (48 mmol/mol -> 6.543%). Every other parameter and unit passes straight through."""
    if param == "HbA1c" and re.search(r"mmol\s*/?\s*mol", (node_unit or "").lower()):
        m = re.fullmatch(r"\s*(\d{1,3}(?:\.\d+)?)\s*", str(value_str) or "")
        if m:
            return 0.09148 * float(m.group(1)) + 2.152
    return _to_patient_unit_base(param, value_str, node_unit)


def _lvef_fraction_fix(param, v):
    """LVEF fraction convention -> percent (0.40 -> 40.0). Only for resolved LVEF <= 1.0."""
    if param == "LVEF" and v is not None and not isinstance(v, Interval) and v <= 1.0:
        return v * 100.0
    return v


def _clean(value_str: str):
    """-> (cleaned_numeric_part, unit_from_value or None). Drops parentheticals, a leading
    comparator, and a trailing unit token."""
    s = _PAREN.sub("", str(value_str or "")).strip()
    s = _LEAD_COMP.sub("", s)
    unit = None
    m = _UNIT_SUFFIX.search(s)
    # only strip a trailing unit token if what remains still contains a number
    if m and re.search(r"\d", s[: m.start()]):
        unit, s = m.group(1), s[: m.start()].strip()
    return s, unit


def _scalar_to_patient_unit(param, num_str, node_unit):
    """Resolve one cleaned scalar through the unit-correction rule; fall back to a replicated
    UNIT_CONV lookup only for 4-digit scalars the 3-digit scalar regex refuses."""
    got = _to_patient_unit_scalar(param, num_str, node_unit)
    if got is not None:
        return got
    m = _SCALAR4.fullmatch(num_str or "")
    if not m or len(m.group(1).split(".")[0]) < 4:
        return None
    v = float(m.group(1))
    nu = (node_unit or "").lower()
    for (p, ure), mult in UNIT_CONV.items():
        if p == param and re.search(ure, nu):
            return v * mult
    return v if param in UNIT_AGNOSTIC else None


def to_patient_unit(param, value_str, node_unit):
    """The value-parse rule, declared before scoring. A corpus VALUE string that is not a clean
    scalar still carries a bound: interval forms ("120-129", "45 to <60"), unit-suffixed scalars
    ("35%"), compound dual-unit forms ("<7% (<53 mmol/mol)") and 4-digit bounds all resolve here.

    Semantics: a parenthetical alternate is dropped and the primary expression parsed; an embedded
    leading comparator is stripped (the comparator FIELD stays authoritative); a trailing unit token
    supplies the unit only when the node unit is empty; a per-bound unit suffix inside an interval is
    stripped per bound; each bound routes through the unit-correction rule, so conversions apply per
    bound. A BP composite ("160/100") on a single-component row resolves to that parameter's own
    component. An LVEF threshold resolved at or below 1.0 is the fraction convention and is scaled to
    percent. Disjunctions and referenced expressions stay unparseable, and anything unparseable after
    cleaning returns None: the rule fails closed."""
    got = _to_patient_unit_scalar(param, value_str, node_unit)   # clean-scalar fast path first
    if got is not None:
        return _lvef_fraction_fix(param, got)
    num, vunit = _clean(value_str)
    unit = (node_unit or "").strip() or (vunit or "")
    m = _INTERVAL.match(num)
    if m:
        lo = _lvef_fraction_fix(param, _scalar_to_patient_unit(param, m.group(1), unit))
        hi = _lvef_fraction_fix(param, _scalar_to_patient_unit(param, m.group(3), unit))
        if lo is None or hi is None or not lo < hi:       # fail closed on nonsense
            return None
        return Interval(lo, hi, False, bool(m.group(2)))
    if param in ("SBP", "DBP"):
        m = _BP_COMPOSITE.match(num)
        if m:
            comp_val = m.group(1) if param == "SBP" else m.group(2)
            return _scalar_to_patient_unit(param, comp_val, unit)
    return _lvef_fraction_fix(param, _scalar_to_patient_unit(param, num, unit))


def crosses(patient_val: float, comparator: str, thr: float) -> bool:
    """Does the patient's value satisfy the THRESHOLD-TRIGGERED test (comparator, thr)?"""
    c = comparator or ""
    lt = c in ("<", "less than", "below", "up to") or c == "\u2264" or c == "<="
    le = c in ("\u2264", "<=") or c == "up to"
    gt = c in (">", "greater than", "above", "at least") or c == "\u2265" or c == ">="
    ge = c in ("\u2265", ">=", "at least")
    if lt or le:
        return patient_val <= thr if le else patient_val < thr
    if gt or ge:
        return patient_val >= thr if ge else patient_val > thr
    # no comparator: treat as "near" (within 15% or 5 absolute)
    return abs(patient_val - thr) <= max(5.0, 0.15 * thr)


def _applies_scalar(action, patient_val, comp, thr):
    """Check a scalar threshold using the semantics of its action.

    Most actions use crosses(). For treat_to_target, a goal below X fires at
    or above X, and a goal above X fires at or below X. That distinction
    mattered for HbA1c, where 34 of 50 actions were treat_to_target.
    """
    if action == "treat_to_target" and comp:
        if comp in ("<", "<=", "≤", "less than", "below", "up to", "no more than"):
            return patient_val >= thr                     # above/at a lower-bound goal => treat toward it
        if comp in (">", ">=", "≥", "greater than", "above", "at least"):
            return patient_val <= thr                     # below/at an upper-bound goal
    return crosses(patient_val, comp, thr)


def _interval_fires(v: float, comp: str, t: Interval) -> bool:
    c = (comp or "").strip().lower()
    if c in _DIR_LOW:
        return crosses(v, c, t.hi)                      # near bound: hi for < / <=
    if c in _DIR_HIGH:
        return crosses(v, c, t.lo)                      # near bound: lo for > / >=
    above_lo = v > t.lo or (not t.lo_strict and v == t.lo)
    below_hi = v < t.hi or (not t.hi_strict and v == t.hi)
    return above_lo and below_hi                          # inclusive containment


def applies(action, patient_val, comp, thr):
    """Apply the predeclared scalar and interval threshold rules.

    For intervals, a non-directional comparator checks containment and keeps
    any explicit strict bound. Directional comparisons use the upper bound
    for < and <= or the lower bound for > and >=. A treat_to_target interval
    fires when the value falls outside the goal range.
    """
    if isinstance(thr, Interval):
        inside = _interval_fires(patient_val, "", thr)
        if action == "treat_to_target":
            return not inside                             # inverse: outside the goal
        return _interval_fires(patient_val, comp, thr)
    return _applies_scalar(action, patient_val, comp, thr)


# Apply the corpus scope to every arm. The primary scope includes recommendations.
# The "all" sensitivity also includes threshold-bearing practice points.
# Filter before the top-k cut so out-of-scope hits do not use up ranked slots.
SCOPE = "all"
_KIND: dict = {}


def load_scope(drv, scope: str) -> None:
    global SCOPE, _KIND
    SCOPE = scope
    _KIND = {r["i"]: r["k"] for r in drv.execute_query(
        "MATCH (r:Recommendation) RETURN r.id AS i, r.node_kind AS k").records}


def in_scope(rid) -> bool:
    if SCOPE == "all":
        return True
    if rid is None:
        return True          # chunk text with no parent rec: not an EXCLUDED recommendation
    return _KIND.get(rid) == "recommendation"


def _cap_tokens(texts, budget: int):
    """Cap an excerpt list by whitespace-token count, keeping excerpts whole.

    A nonpositive budget disables the cap. Always keep the first excerpt,
    even if it exceeds the budget, so the reader has something to score.
    """
    if budget <= 0:
        return list(texts)
    out, used = [], 0
    for t in texts:
        n = len(str(t).split())
        if out and used + n > budget:
            break
        out.append(t)
        used += n
    return out


def _scoped_topk(fetch, k: int, over: int = 4, cap: int = 400):
    """Filter to the requested scope before cutting the result list to k.

    For recommendation scope, fetch extra units to account for the corpus mix
    (about 72% recommendations). Return the in-scope units found within cap.
    """
    if SCOPE == "all":
        return fetch(k)[:k]
    n = min(max(k * over, k), cap)
    got = [u for u in fetch(n) if in_scope(u[0])]
    return got[:k]


# ── dense vectors: local side-car only; no embedding endpoint is reachable ──────────────
_CORPUS_SIDE_CAR: tuple | None = None


def _corpus_side_car():
    """(ids, vecs) for every :Recommendation, from the local encoder freeze. Loaded once."""
    global _CORPUS_SIDE_CAR
    if _CORPUS_SIDE_CAR is None:
        npz = np.load(CORPUS_RECS_NPZ, allow_pickle=False)
        _CORPUS_SIDE_CAR = ([str(x) for x in npz["ids"]], npz["vecs"].astype(np.float32))
        print(f"[arms] dense recs -> side-car {CORPUS_RECS_NPZ.name} "
              f"({len(_CORPUS_SIDE_CAR[0])} recs)", flush=True)
    return _CORPUS_SIDE_CAR


def _dense_recs(driver, qvec, k):
    """Top-k recommendations by cosine against the local side-car vectors, hydrated from the
    graph. The graph's own vector property is never read, so every dense score in this run comes
    from the one pinned local encoder pass."""
    ids, vecs = _corpus_side_car()
    qv = np.asarray(qvec, dtype=np.float32)
    s = vecs @ qv
    order = np.argsort(-s)[:k]
    top = [ids[i] for i in order]
    rows = driver.execute_query(
        "MATCH (r:Recommendation) WHERE r.id IN $ids "
        "OPTIONAL MATCH (g:Guideline)-[:HAS_RECOMMENDATION]->(r) "
        f"RETURN {gr._REC_FIELDS}", ids=top).records
    by_id = {}
    for r in rows:
        d = dict(r)
        by_id[d.get("node_id") or d.get("id")] = d
    out = []
    for i in order:
        d = by_id.get(ids[i])
        if d is None:
            continue
        d = dict(d)
        d["score"] = float(s[i])
        out.append(d)
    return out


def embed_queries(texts, client=None):
    """Refused by design: every query vector must come from the local encoder freeze cache, so an
    uncached vignette is a build error rather than a silently different encoder."""
    raise SystemExit("embed_queries REFUSED: every query vector must come from the local "
                     "encoder freeze cache; an uncached vignette is a build error")


def _require_local_vector_indexes() -> None:
    """Refuse to run unless the two local vector indexes are online, so the graph-side arms cannot
    silently fall back to a differently-encoded index."""
    drv = gr.get_driver()
    names = {r["name"] for r in drv.execute_query(
        "SHOW INDEXES YIELD name, type WHERE type = 'VECTOR' RETURN name").records}
    need = {"chunk_embedding_local", "recommendation_embedding_local"}
    if not need <= names:
        raise SystemExit(f"local vector indexes missing: {sorted(need - names)}")


# ── the seven arms ──────────────────────────────────────────────────────────
# Ranked arms return (rec_id, text). Use the ID to measure which actions the
# retrieved pool contains and show the text to the reader.

def graph_units(drv, param, patient_val):
    """:ActionAtValue units for `param` that APPLY to the patient (action-aware crossing) -> [(rid, action, text)]."""
    rows = drv.execute_query(
        "MATCH (r:Recommendation)-[:ASSERTS_ACTION]->(t:ActionAtValue {parameter:$p}) "
        "RETURN t.value AS v, t.comparator AS c, t.unit AS u, t.action AS a, r.id AS rid, r.text AS text",
        p=param).records
    out = []
    for r in rows:
        thr = to_patient_unit(param, r["v"], r["u"])
        if thr is None:
            continue
        comp = (r["c"] or "").strip().lower()
        comp = "" if comp in ("approx", "none", "~", "range") else comp
        if applies(r["a"], patient_val, comp, thr) and in_scope(r["rid"]):
            out.append((r["rid"], r["a"], r["text"] or ""))
    return out


def chunk_units(drv, qv, k):
    """Top-k :Chunk text, each carrying its PARENT recommendation's id (the reader still sees the
    chunk, not the parent, only the accounting uses the id)."""
    rows = drv.execute_query(
        "CALL db.index.vector.queryNodes('chunk_embedding_local', $k, $q) YIELD node AS c, score "
        "OPTIONAL MATCH (r:Recommendation)-[:HAS_CHUNK]->(c) "
        "RETURN c.text AS text, r.id AS rid, score ORDER BY score DESC", k=k, q=qv).records
    return [(r["rid"], r["text"]) for r in rows if r["text"]]


def rec_units(drv, qv, k):
    return [(r.get("node_id"), r.get("text") or "") for r in _dense_recs(drv, qv, k)]


def hierarchical_units_ids(drv, qv, k):
    """Merge the top-k hits from the two levels of the guideline's hierarchy.

    This collapsed-tree arm is inspired by RAPTOR. It searches recommendation
    and supporting-text indexes with the same encoder, so it can merge their
    hits by cosine score. Return up to k distinct texts with recommendation
    IDs for availability scoring. The hierarchy comes from the source.
    """
    pool = []
    for r in drv.execute_query(
            "CALL db.index.vector.queryNodes('chunk_embedding_local', $k, $q) YIELD node AS c, score "
            "OPTIONAL MATCH (r:Recommendation)-[:HAS_CHUNK]->(c) "
            "RETURN c.text AS text, r.id AS rid, score ORDER BY score DESC", k=k, q=qv).records:
        if r["text"]:
            pool.append((float(r["score"]), r["rid"], r["text"]))
    for r in drv.execute_query(
            "CALL db.index.vector.queryNodes('recommendation_embedding_local', $k, $q) YIELD node AS rec, score "
            "RETURN rec.text AS text, rec.id AS rid, score ORDER BY score DESC", k=k, q=qv).records:
        if r["text"]:
            pool.append((float(r["score"]), r["rid"], r["text"]))
    pool.sort(key=lambda x: x[0], reverse=True)
    seen, out = set(), []                                          # a rec and its chunk can overlap -> dedupe
    for _, rid, t in pool:
        if t in seen:
            continue
        seen.add(t)
        out.append((rid, t))
        if len(out) >= k:
            break
    return out


def reranked_units(drv, qv, k, pool_n, query_text, model=None):
    """Re-score a cosine pool with the local cross-encoder and return its top k.

    Recall kept rising out to a pool of 200 in this corpus. The runs compare
    pools of 50, 100, and 200. Most pairs overlap, but the approximate vector
    index returned a non-prefix top 50 for two of six checked queries.

    The cache stores scores per query and recommendation ID for the given
    model revision. Each pool gets ranked on its own scores. In the measured
    run, cross-encoding took 10.1 seconds per case and retrieval took 0.18,
    so using cached pair scores matters when only a few passages change.
    A graph fingerprint invalidates the cache after a changed ingest.
    """
    import rerank_arm                     # the cross-encoder comparator arm
    pool = _scoped_topk(lambda n: rec_units(drv, qv, n), pool_n, cap=max(1200, pool_n * 4))
    if not pool:
        return []
    name = model or rerank_arm.DEFAULT_MODEL
    repo, rev = rerank_arm.MODELS[name]
    qh = hashlib.sha256(f"{repo}@{rev}\x00{query_text}".encode()).hexdigest()
    global _KCACHE_HIT, _KCACHE_MISS
    with _KCACHE_LOCK:
        known = dict(_KCACHE.get(qh) or {})
    todo = [u for u in pool if u[0] not in known]
    if todo:
        fresh = rerank_arm.score(query_text, [str(u[1]) for u in todo], name=name)
        with _KCACHE_LOCK:
            slot = _KCACHE.setdefault(qh, {})
            slot.update({u[0]: s for u, s in zip(todo, fresh)})
            known = dict(slot)
            _KCACHE_MISS += len(todo)
            if _KCACHE_MISS % 2000 < len(todo):
                _kcache_flush()
    _KCACHE_HIT += len(pool) - len(todo)
    return [pool[i] for i in rerank_arm.order_by([known[u[0]] for u in pool], k)]


def vec_meta_units(drv, qv, k, fire):
    """Rank the exact-key firing set by cosine and keep up to k.

    Compare this control with the predicate arms to measure the effect of
    cutting an otherwise shared candidate set to k.
    """
    rank = {r.get("node_id"): i for i, r in enumerate(_dense_recs(drv, qv, max(k, 200)))}
    ordered = sorted(fire, key=lambda u: rank.get(u[0], 10 ** 9))[:k]
    return [(rid, txt) for rid, _a, txt in ordered]


# ── caches ──────────────────────────────────────────────────────────────────
_RCACHE: dict = {}
_RCACHE_F: Path | None = None
_RCACHE_LOCK = threading.Lock()
_RCACHE_HIT = _RCACHE_MISS = 0

_KCACHE: dict = {}
_KCACHE_F: Path | None = None
_KCACHE_FP: dict | None = None
# reranked_units flushes the pair cache while holding this lock at each 2000-miss crossing, and the
# flush re-acquires it; an RLock keeps the identical acquire/release discipline without deadlocking.
_KCACHE_LOCK = threading.RLock()
_KCACHE_HIT = _KCACHE_MISS = 0


_FP_VOLATILE = ("retrieved_at",)


def _stable_fp(fp: dict) -> dict:
    """Keep graph identity fields and drop timestamps and other volatile fields."""
    return {k: v for k, v in (fp or {}).items() if k not in _FP_VOLATILE}


def _kcache_load(path: Path, drv) -> None:
    """Reuse cross-encoder scores only if the graph fingerprint matches.

    A re-ingest can attach different text to the same recommendation IDs.
    Compare stable fingerprint fields so retrieval timestamps do not force
    a cache miss on every run.
    """
    global _KCACHE, _KCACHE_F, _KCACHE_FP
    _KCACHE_F = path
    _KCACHE_FP = _stable_fp(gr.graph_fingerprint(drv))
    doc = json.loads(path.read_text()) if path.exists() else {}
    if _stable_fp(doc.get("fingerprint") or {}) == _KCACHE_FP:
        _KCACHE = doc.get("entries", {})
        print(f"rerank cache: {path.name} ({len(_KCACHE)} entries)", flush=True)
    else:
        _KCACHE = {}
        print(f"rerank cache: {path.name} (empty: "
              f"{'graph fingerprint changed' if doc else 'new file'})", flush=True)


def _atomic_write(path: Path, payload) -> None:
    """Replace the JSON file atomically with a complete version from a sibling
    temporary file. Readers can keep using the old file until the swap.
    """
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def _merge_flush(path: Path, entries: dict, wrap=None) -> dict:
    """Merge the current disk cache with in-memory entries and replace it atomically.

    In-memory entries win if the keys coincide. Re-reading preserves entries
    saved by other runs before the read. Two processes can still overlap
    between reading and replacing the file and lose a flush's new entries.
    """
    on_disk = {}
    if path.exists():
        try:
            doc = json.loads(path.read_text())
            on_disk = (doc.get("entries") if wrap else doc) or {}
        except (json.JSONDecodeError, OSError):
            on_disk = {}          # a corrupt file is a cache miss, never a crash
    merged = {**on_disk, **entries}
    _atomic_write(path, {**wrap, "entries": merged} if wrap else merged)
    return merged


def _kcache_flush() -> None:
    global _KCACHE
    if _KCACHE_F is not None:
        with _KCACHE_LOCK:
            # nested {query_hash: {rec_id: score}}: merge the INNER dicts too, or a second process
            # working on the same query would drop our pairs for it.
            mine = {q: dict(v) for q, v in _KCACHE.items()}
        on_disk = {}
        if _KCACHE_F.exists():
            try:
                doc = json.loads(_KCACHE_F.read_text())
                if _stable_fp(doc.get("fingerprint") or {}) == _KCACHE_FP:
                    on_disk = doc.get("entries") or {}
            except (json.JSONDecodeError, OSError):
                on_disk = {}
        for q, pairs in on_disk.items():
            mine[q] = {**pairs, **mine.get(q, {})}
        _atomic_write(_KCACHE_F, {"fingerprint": _KCACHE_FP, "entries": mine})


def _reader_identity() -> str:
    """Return the reader component ID for cache keys.

    The ID includes transport, model, and decoding settings. The local
    reader sweep supplies its weights-based ID at call time.
    """
    return READER_IDENTITY


def _rcache_load(path: Path) -> None:
    global _RCACHE, _RCACHE_F
    _RCACHE_F = path
    _RCACHE = json.loads(path.read_text()) if path.exists() else {}
    print(f"reader cache: {path.name} ({len(_RCACHE)} entries)", flush=True)


def _rcache_flush() -> None:
    global _RCACHE
    if _RCACHE_F is not None:
        _RCACHE = _merge_flush(_RCACHE_F, _RCACHE)


def reader(ds, vignette, excerpts):
    """Read the retrieved excerpts and return the action labels they support.

    Cache by the rendered prompt, reader identity, and character cap per
    excerpt. The 2,000-character cap fits the study's evidence windows.
    Changing the reference rule leaves the prompt unchanged. Rerank pool
    and token-budget runs can also reuse a result when the same text is shown.
    The cache reuses the recorded temperature-0 output for matching requests.
    """
    global _RCACHE_HIT, _RCACHE_MISS
    if not excerpts:
        return set()
    exc = "\n".join(f"[{i}] {t[:EXCERPT_CAP]}" for i, t in enumerate(excerpts))
    vocab = "\n".join(f"  {k}: {v}" for k, v in G.GLOSS.items())
    prompt = READER_PROMPT.format(vignette=vignette, excerpts=exc, vocab=vocab)
    ck = hashlib.sha256(f"{_reader_identity()}\x00cap{EXCERPT_CAP}\x00{prompt}".encode()).hexdigest()
    with _RCACHE_LOCK:
        hit = _RCACHE.get(ck)
    if hit is not None:
        _RCACHE_HIT += 1
        return {a for a in hit if a in G.ACTIONS}
    out = ds.generate(prompt, READER_SCHEMA)
    acts = {a for a in out.get("applicable", []) if a in G.ACTIONS}
    with _RCACHE_LOCK:
        _RCACHE[ck] = sorted(acts)
        _RCACHE_MISS += 1
        if _RCACHE_MISS % 50 == 0:
            _rcache_flush()
    return acts


def prf(pred: set, gold: set):
    if not gold:
        return None
    tp = len(pred & gold)
    rec = tp / len(gold)
    prec = tp / len(pred) if pred else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"recall": rec, "precision": prec, "f1": f1}


# Use the same fixed action lexicon and retrieved excerpts to check whether
# the arm ranking depends on the model reader. The rule reader matches action
# language alone, so it can return actions whose thresholds or populations
# do not apply. Treat its precision as a proxy when comparing arms.
# The case-insensitive patterns come from the action gloss.
LEXICON = {
    "start_or_initiate": [
        r"initiat\w*", r"\bstart(?:ed|ing|s)?\b", r"commenc\w*", r"\bbegin\b", r"\binitiation\b",
        r"\badd(?:ed|ing|s)?\b(?=[^.]*\b(therapy|agent|inhibitor|treatment|drug|medication)\b)",
        r"\boffer(?:ed|ing|s)?\b", r"\bintroduc\w*", r"should (?:be )?(?:started|initiated|offered)",
    ],
    "stop_or_avoid": [
        r"stop\w*", r"discontinu\w*", r"withhold\w*", r"\bavoid\w*", r"cease\w*", r"contraindicat\w*",
        r"do not (?:use|start|give|initiate)", r"should not be (?:used|given|started)", r"\bhold\b",
    ],
    "adjust_dose": [
        r"titrat\w*", r"dose adjust\w*", r"adjust\w* the dose", r"up-?titrat\w*", r"down-?titrat\w*",
        r"reduc\w* the dose", r"increas\w* the dose", r"dose reduction", r"modify\w* the dose",
        r"\bhalve\b", r"\bdouble the dose\b",
    ],
    "refer": [
        r"refer\w*", r"referral", r"specialist", r"nephrolog\w*", r"cardiolog\w*", r"endocrinolog\w*",
        r"dialysis planning", r"transplant\w* (?:assessment|referral|list)",
    ],
    "screen_or_diagnose": [
        r"screen\w*", r"diagnos\w*", r"\bconfirm\w*", r"test(?:ing|ed|s)? for", r"assess\w* for",
        r"evaluat\w* for", r"\bdetect\w*", r"case[- ]?finding", r"\bwork[- ]?up\b",
    ],
    "eligibility_criterion": [
        r"eligib\w*", r"\bcriteri\w*", r"candidate\w* for", r"\bqualif\w*", r"threshold for (?:initiating|treatment)",
        r"indication\w* for",
    ],
    "monitor_or_repeat": [
        r"monitor\w*", r"recheck\w*", r"re-?measur\w*", r"repeat\w* (?:the )?(?:measurement|test|assessment)",
        r"surveillance", r"annual\w*", r"every \d+\s*(?:months|weeks|years)", r"follow[- ]?up (?:measurement|testing)",
        r"regular\w* (?:measur|monitor|assess)", r"periodic\w*", r"at least (?:once |twice )?(?:a|per) year",
    ],
    "treat_to_target": [
        r"treat(?:ing)? to (?:a )?target", r"\btarget\b", r"\bgoal\b", r"aim (?:for|to)", r"achiev\w* a",
        r"lower\w* .{0,30} to (?:below|<|less than)", r"maintain\w* .{0,20}(?:below|<|target)",
        r"treat\w* to (?:below|<)",
    ],
}
# Compile each fragment as authored, case-insensitive. Fragments already carry their own boundaries
# (\b or \w*), so no auto-prefixing: what you read in LEXICON is exactly what matches.
_COMPILED = {a: [re.compile(p, re.IGNORECASE) for p in frags] for a, frags in LEXICON.items()}


def rule_read(excerpts, actions=None):
    """excerpts: list[str] retrieved for one case (any arm). Returns the set of enum actions whose language
    appears in ANY excerpt. `actions` optionally restricts to a known enum (defaults to LEXICON keys)."""
    blob = "\n".join(excerpts or [])
    if not blob.strip():
        return set()
    allowed = set(actions) if actions is not None else set(LEXICON)
    out = set()
    for a, pats in _COMPILED.items():
        if a in allowed and any(p.search(blob) for p in pats):
            out.add(a)
    return out


# ── reader backend: Amazon Bedrock, seat kimi ──────────────────────────────────────────
class BedrockReaderBackend:
    """Backend contract: .generate(prompt, json_schema) -> dict. Bedrock transport, Flex service
    tier, rows booked to the one spend ledger under the budget refusal. Only reader-cache misses
    ever reach this class."""

    def __init__(self):
        self.lock = threading.Lock()

    def generate(self, prompt: str, json_schema: dict) -> dict:
        assert json_schema == READER_SCHEMA, "reader schema drifted"
        with R._budget_lock:
            if R._spent >= R.BUDGET_USD:
                raise R.BudgetExhausted(f"ledger ${R._spent:.2f} >= ${R.BUDGET_USD}")
        identity = {"protocol": R.PROTOCOL, "cohort": "mimic", "stage": "reader",
                    "seat": SEAT, "model_id": MODEL_ID, "service_tier": R.TIER[SEAT],
                    "schema_sha": R.sha(json.dumps(MC.READER_SCHEMA_M3, sort_keys=True)),
                    "prompt_sha": R.sha(prompt), "max_tokens": READER_CAP}
        rkey = R.sha(json.dumps(identity, sort_keys=True))
        rejects, last = 0, None
        for attempt in range(1, 4):                       # billed attempts, runner discipline
            t0 = time.time()
            try:
                with R._sem[SEAT]:
                    call = R.call_converse if TRANSPORT == "converse" else R.call_mantle
                    while True:
                        try:
                            obj, ti, to, fb, granted = call(
                                SEAT, MODEL_ID, prompt, MC.READER_SCHEMA_M3,
                                "reader", READER_CAP)
                            break
                        except Exception as e:            # noqa: BLE001
                            if R._is_reject(str(e)) and rejects < R.MAX_REJECT_RETRIES:
                                rejects += 1
                                time.sleep(min(4 * rejects, 45))
                                continue
                            raise
            except Exception as e:                        # noqa: BLE001
                last = e
                time.sleep(8)
                continue
            mult = 0.5 if granted == "flex" else 1.0
            cost = (ti * R.RATES[SEAT]["in"] + to * R.RATES[SEAT]["out"]) * mult / 1e6
            total = R._charge(cost)
            conform = isinstance(obj, dict) and isinstance(obj.get("applicable"), list)
            lrec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "protocol": R.PROTOCOL,
                    "seat": SEAT, "model_id": MODEL_ID, "stage": "reader",
                    "cohort": "mimic", "request_key": rkey,
                    "request_sha": identity["prompt_sha"], "in_tok": ti, "out_tok": to,
                    "cost_usd": round(cost, 6), "latency_s": round(time.time() - t0, 1),
                    "conformant": conform, "validate_error": None if conform
                    else "applicable missing/not-list", "fallback": fb,
                    "service_tier": R.TIER[SEAT], "granted_tier": granted or "default",
                    "billed_attempt": attempt, "rejects": rejects,
                    "cum_spend_usd": round(total, 4)}
            with R._ledger_lock, open(R.LEDGER, "a") as f:
                f.write(json.dumps(lrec) + "\n")
            if conform:
                return obj
            last = RuntimeError(lrec["validate_error"])
        raise RuntimeError(f"reader failed after 3 billed attempts: {last}")


_BACKEND = None

# Module-level arm-list override. None means the arm list the CLI flags select. The reader ladder
# assigns its fixed subset here, so every tier is retrieved and scored over the same three arms.
ARMS = None


def _reader_backend():
    """The reader backend for this process. Defaults to the Bedrock seat; the reader ladder replaces
    this function with one returning its loopback backend, and run_with_argv() takes one directly."""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = BedrockReaderBackend()
    return _BACKEND


def main():
    """Score every arm over the frozen reference. Reads sys.argv; see run_with_argv()."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gold", default=str(GOLD_F), help="frozen action-reference JSON")
    ap.add_argument("--cand", default=str(CAND_F), help="candidates JSON (for vignettes)")
    ap.add_argument("--out", default=str(OUT), help="output report JSON")
    ap.add_argument("--reader", choices=["llm", "rule"], default="llm",
                    help="llm = the Bedrock reader maps text->actions (default); rule = the "
                         "deterministic keyword classifier, an LLM-FREE triangulation baseline")
    ap.add_argument("--all-arms", dest="all_arms", action="store_true",
                    help="run all seven arms: chunks, rec_units, reranked (PRIMARY ranked "
                         "baseline), hierarchical, vec_meta (matched control), graph, hash_index "
                         "(PRIMARY predicate arm).")
    ap.add_argument("--rerank-pool", type=int, default=200,
                    help="cosine pool depth fed to the cross-encoder (ladder: 50 / 100 / 200; 200 primary)")
    ap.add_argument("--rerank-model", default=None, help="rerank_arm.MODELS key; default bge-reranker-v2-m3")
    ap.add_argument("--scope", choices=["recommendation", "all"], default="recommendation",
                    help="the declared corpus scope, applied symmetrically to every arm. "
                         "'recommendation' = PRIMARY; 'all' adds threshold-bearing practice points "
                         "(SENSITIVITY).")
    ap.add_argument("--token-budget", dest="token_budget", type=int, default=0,
                    help="SENSITIVITY: cap every arm at the same maximum reader-input tokens "
                         "(whitespace tokens, whole excerpts). 0 = off (primary run). Answers the "
                         "reviewer objection that k units is not a matched content budget.")
    ap.add_argument("--reader-cache", dest="reader_cache", default=str(READER_CACHE),
                    help="reader-output cache path. The reader is temperature-0 and keyed on the "
                         "EXACT prompt plus the reader component id and the excerpt cap, so a hit "
                         "returns what a fresh call would have; changing the reader component "
                         "misses rather than launders.")
    ap.add_argument("--no-reader-cache", dest="no_reader_cache", action="store_true",
                    help="bypass the reader cache and re-issue every call (use to verify the cache is "
                         "inert, or if the reader is ever made non-deterministic)")
    ap.add_argument("--rerank-cache", dest="rerank_cache", default=str(RERANK_CACHE),
                    help="cross-encoder pair-score cache path. Keyed on model@revision and the "
                         "(query, passage) pair; guarded by the graph fingerprint, since the pool "
                         "comes from Neo4j.")
    ap.add_argument("--no-rerank-cache", dest="no_rerank_cache", action="store_true",
                    help="bypass the rerank cache and rescore every pool on the GPU (use to verify "
                         "the cache is inert)")
    ap.add_argument("--emb-cache", dest="emb_cache", default=str(QCACHE),
                    help="query-vector cache from the local encoder freeze. Every vignette must "
                         "already be in it: there is no embedding endpoint in this run.")
    ap.add_argument("--gold-rule", dest="gold_rule", default="primary",
                    choices=["primary", "majority", "unanimous", "strict2"],
                    help="Which of the three panel-aggregation rules defines the reference set. "
                         "'primary' uses the reference file's own `gold_actions` (= majority, the "
                         "rule fixed before scoring). 'unanimous' and 'strict2' are the DECLARED "
                         "SENSITIVITIES: same votes, different decision rule, so a result that only "
                         "survives one rule is visible as such instead of being reported as the result.")
    args = ap.parse_args()

    gold_f = Path(args.gold)
    cand_f = Path(args.cand)
    out_f = Path(args.out)
    print(f"gold={gold_f.name} cand={cand_f.name} out={out_f.name}", flush=True)

    gold = {(g["patient_id"], g["param"], g["value"]): g for g in json.loads(gold_f.read_text())["gold"]}
    # Re-point `gold_actions` at the requested aggregation rule BEFORE anything reads it, so every
    # downstream computation (gold_extractable, the reader target, the F1) is consistent. Failing
    # loudly on a reference file that carries no per-rule votes is deliberate: silently falling back
    # to `gold_actions` would report a majority-rule result under a `--gold-rule strict2` label.
    if args.gold_rule != "primary":
        no_rules = [k for k, g in gold.items() if args.gold_rule not in (g.get("gold_actions_by_rule") or {})]
        if no_rules:
            raise SystemExit(f"--gold-rule {args.gold_rule}: {len(no_rules)} of {len(gold)} reference rows "
                             f"carry no `gold_actions_by_rule` (e.g. {no_rules[0]}). Re-run the "
                             f"action-reference judge stage.")
        for g in gold.values():
            g["gold_actions"] = g["gold_actions_by_rule"][args.gold_rule]
    vign = {(c["patient_id"], c["param"], c["value"]): c["vignette"]
            for c in json.loads(cand_f.read_text())["cases"]}
    cases = list(gold.values())
    if args.limit:
        cases = cases[:args.limit]
    ds = _reader_backend() if args.reader == "llm" else None  # the rule reader needs no backend
    drv = gr.get_driver()
    load_scope(drv, args.scope)
    n_rec = sum(1 for k in _KIND.values() if k == "recommendation")
    print(f"scope={args.scope}  ({n_rec}/{len(_KIND)} recommendation-kind nodes in graph)", flush=True)
    # read the module-level override through globals(), since `ARMS` is rebound as a local below
    _arms_override = globals().get("ARMS")
    ARMS = ["chunks", "rec_units", "hierarchical", "graph"]
    if args.all_arms:
        # PRIMARY CONTRAST = hash_index vs reranked, declared before scoring. `graph` stays in as an
        # implementation-invariance control, not as the headline arm.
        ARMS = ["chunks", "rec_units", "reranked", "hierarchical", "vec_meta", "graph", "hash_index"]
    if _arms_override:
        ARMS = list(_arms_override)
    print(f"reader={args.reader} arms={ARMS}", flush=True)

    # The flat, edge-free dump the hash arm reads. Materialised once: it IS the graph with its edges
    # replaced by a rec_id column, so `hash_index` differing from `graph` is a bug in one of them.
    HIDX = {}
    if "hash_index" in ARMS or "vec_meta" in ARMS:
        import pop_fair_exactkey as EK     # the exact-key predicate index
        HIDX = EK.hash_index(EK.dump_table(drv))
        print(f"hash index: {sum(len(v) for v in HIDX.values())} ActionAtValue rows over "
              f"{len(HIDX)} parameters", flush=True)

    # QUERY-VECTOR CACHE. Vignettes are FIXED across runs, so each distinct vignette is embedded ONCE
    # by the local encoder freeze and reused here. That makes retrieval deterministic (only the reader
    # then varies) and keeps every dense score in one encoder's space.
    EMBED_CACHE = Path(args.emb_cache)
    print(f"query-vector cache: {EMBED_CACHE.name}", flush=True)
    if args.reader == "llm" and not args.no_reader_cache:
        _rcache_load(Path(args.reader_cache))
    if "reranked" in ARMS and not args.no_rerank_cache:
        _kcache_load(Path(args.rerank_cache), drv)
    emb = json.loads(EMBED_CACHE.read_text()) if EMBED_CACHE.exists() else {}
    todo = sorted({vign.get((g["patient_id"], g["param"], g["value"]), "") for g in cases} - set(emb) - {""})
    if todo:
        embed_queries(todo)            # refuses: an uncached vignette is a build error
    print(f"query vectors ready ({len(emb)} cached)", flush=True)

    def score_case(g):
        key = (g["patient_id"], g["param"], g["value"])
        v = vign.get(key, "")
        gt = set(g["gold_actions"])
        qv = np.asarray(emb[v] if v in emb else embed_queries([v])[0], dtype=np.float32)
        gu = graph_units(drv, g["param"], g["value"])
        g_actions_all = {a for _, a, _ in gu}                     # extraction coverage at this value
        ge = gt & g_actions_all                                   # gold_extractable

        # every ranked arm as (rec_id, text); predicate arms as (rec_id, action, text)
        units = {"chunks": _scoped_topk(lambda n: chunk_units(drv, qv, n), args.k),
                 "rec_units": _scoped_topk(lambda n: rec_units(drv, qv, n), args.k),
                 "hierarchical": _scoped_topk(lambda n: hierarchical_units_ids(drv, qv, n), args.k),
                 "graph": [(rid, txt) for rid, _a, txt in gu]}
        if "reranked" in ARMS:
            # scope-filter the POOL, not the reranked output: the cross-encoder should get a full
            # in-scope pool of `rerank_pool` to rank, otherwise the scope also shallows the pool.
            units["reranked"] = reranked_units(drv, qv, args.k, args.rerank_pool, v, args.rerank_model)
        fire = gu
        if "hash_index" in ARMS or "vec_meta" in ARMS:
            import pop_fair_exactkey as EK  # the exact-key predicate index
            fire = [u for u in EK.hash_units(HIDX, g["param"], g["value"]) if in_scope(u[0])]
            if "hash_index" in ARMS:
                units["hash_index"] = [(rid, txt) for rid, _a, txt in fire]
            if "vec_meta" in ARMS:
                units["vec_meta"] = vec_meta_units(drv, qv, args.k, fire)

        # STAGE 1 of the decomposition: what the pool CONTAINS, before the reader touches it. An
        # action is available to an arm if the arm retrieved a recommendation that the extraction
        # says fires that action at this patient's value. Same definition for every arm.
        fires_by_rid = collections.defaultdict(set)
        for rid, act, _t in fire:
            fires_by_rid[rid].add(act)

        def pool_actions(us):
            out = set()
            for rid, *_ in us:
                out |= fires_by_rid.get(rid, set())
            return out

        def rd(excerpts):
            return reader(ds, v, excerpts) if args.reader == "llm" else rule_read(excerpts, G.ACTIONS)

        # Equal unit counts can contain different amounts of text. Apply the shared
        # token budget after retrieval, keeping the first unit so the reader has context.
        shown = {a: _cap_tokens([t for _rid, t in units[a]][:args.k], args.token_budget) for a in ARMS}
        preds = {a: rd(shown[a]) for a in ARMS}
        # Measure availability before the reader budget cuts the retrieved pool.
        avail = {a: pool_actions(units[a]) for a in ARMS}
        return {"key": "|".join(map(str, key)), "param": g["param"], "value": g["value"],
                "family": g.get("family"),
                "gold_text": sorted(gt), "gold_extractable": sorted(ge),
                "n_graph_units_crossed": len(gu),
                "firing_set": sorted({rid for rid, _a, _t in fire}),
                "pred": {a: sorted(preds[a]) for a in ARMS},
                "vs_text": {a: prf(preds[a], gt) for a in ARMS},
                "vs_extractable": {a: prf(preds[a], ge) for a in ARMS},
                # per-arm budget accounting: k is NOT a matched budget across arm families, so report
                # what each arm actually handed the reader instead of asserting parity.
                "n_units": {a: len(units[a]) for a in ARMS},
                # counted from what the reader ACTUALLY received, so these stay truthful under a
                # token budget instead of reporting the pre-budget k cut.
                "n_units_shown": {a: len(shown[a]) for a in ARMS},
                "n_units_truncated": {a: len(units[a]) - len(shown[a]) for a in ARMS},
                "n_unique_recs": {a: len({rid for rid, *_ in units[a] if rid}) for a in ARMS},
                "reader_input_tokens": {a: int(sum(len(str(t).split()) for t in shown[a]))
                                        for a in ARMS},
                # stages 1 and 3 of the decomposition (stage 2 is vs_extractable above)
                "pool_coverage": {a: (round(len(avail[a] & ge) / len(ge), 4) if ge else None)
                                  for a in ARMS},
                "realisation": {a: (round(len(preds[a] & avail[a] & ge) / len(avail[a] & ge), 4)
                                    if (avail[a] & ge) else None) for a in ARMS}}

    from concurrent.futures import ThreadPoolExecutor, as_completed
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        for fut in as_completed([ex.submit(score_case, g) for g in cases]):
            rows.append(fut.result())
            done += 1
            if done % 10 == 0:
                print(f"  scored {done}/{len(cases)}", flush=True)
    _rcache_flush()
    _kcache_flush()
    if args.reader == "llm":
        print(f"reader calls: {_RCACHE_MISS} issued, {_RCACHE_HIT} served from cache "
              f"({_RCACHE_HIT / max(1, _RCACHE_HIT + _RCACHE_MISS):.1%} hit)", flush=True)
    if "reranked" in ARMS:
        print(f"rerank pairs: {_KCACHE_MISS} scored on GPU, {_KCACHE_HIT} served from cache "
              f"({_KCACHE_HIT / max(1, _KCACHE_HIT + _KCACHE_MISS):.1%} hit)", flush=True)

    def agg(denom, metric):
        return {a: round(float(np.mean([r[denom][a][metric] for r in rows if r[denom][a]])), 4) for a in ARMS}

    def paired_spread(other):
        """per-patient sign(graph.f1 - other.f1) vs gold_extractable; a min < 0 means the spread crosses zero."""
        return [int((r["vs_extractable"]["graph"]["f1"] > r["vs_extractable"][other]["f1"])
                - (r["vs_extractable"]["graph"]["f1"] < r["vs_extractable"][other]["f1"]))
                for r in rows if r["vs_extractable"].get("graph") and r["vs_extractable"].get(other)]

    paired = paired_spread("rec_units")
    paired_hier = paired_spread("hierarchical")           # graph vs the strongest VECTOR baseline

    def mean_arm(field):
        out = {}
        for a in ARMS:
            xs = [r[field][a] for r in rows if r.get(field, {}).get(a) is not None]
            out[a] = round(float(np.mean(xs)), 4) if xs else None
        return out

    rep = {
        "n_cases": len(rows), "k": args.k,
        "arms": ARMS,
        "scope": args.scope,
        "gold_rule": args.gold_rule,
        "gold_rule_note": ("which panel-aggregation rule defined the reference set. 'primary' = the "
                           "reference file's own gold_actions (the panel majority); 'unanimous' and "
                           "'strict2' are the declared sensitivities."),
        "scope_note": ("the declared corpus scope. 'recommendation' = primary; 'all' adds "
                       "threshold-bearing practice points. Applied symmetrically: predicate arms "
                       "filter their firing set, ranked arms filter the pool BEFORE the top-k cut so "
                       "the reader still sees k units."),
        "n_recommendation_kind": n_rec, "n_graph_rec_nodes": len(_KIND),
        "primary_contrast": ({"predicate": "hash_index", "ranked": "reranked",
                              "endpoint": "firing-set macro action F1 vs gold_extractable",
                              "rerank_pool": args.rerank_pool} if args.all_arms else None),
        "budget_note": ("RETRIEVAL differs by arm family: ranked arms return at most k units, while "
                        "predicate arms enumerate every unit whose predicate fires. The READER budget "
                        "is matched at k for every arm: a predicate arm whose firing set exceeds k is "
                        "truncated exactly as a ranked arm is, and `n_units_truncated` reports how "
                        "often that bites. So this is not a uniform-k claim about retrieval, and it is "
                        "not an unbounded-context advantage for the predicate arms either. Units, "
                        "unique recommendations and reader-input tokens are reported per arm, and "
                        "vec_meta is the matched control isolating exact filtering (same key set, "
                        "cosine-ranked, cut to k) from exhaustive enumeration."),
        "per_arm_units_retrieved": mean_arm("n_units"),
        "per_arm_units_shown_to_reader": mean_arm("n_units_shown"),
        "per_arm_units_truncated": mean_arm("n_units_truncated"),
        "per_arm_unique_recs": mean_arm("n_unique_recs"),
        "per_arm_reader_tokens": mean_arm("reader_input_tokens"),
        "decomposition": {"pool_coverage": mean_arm("pool_coverage"),
                          "realisation": mean_arm("realisation"),
                          "note": "pool_coverage = share of gold_extractable present ANYWHERE in the "
                                  "arm's retrieved set; realisation = share of the AVAILABLE gold the "
                                  "reader actually emitted. Separates a retrieval miss from a reading miss."},
        "n_firing_sets": len({tuple(r["firing_set"]) for r in rows}),
        "mean_gold_text": round(float(np.mean([len(r["gold_text"]) for r in rows])), 2),
        "mean_gold_extractable": round(float(np.mean([len(r["gold_extractable"]) for r in rows])), 2),
        "extraction_coverage": round(float(np.mean([len(r["gold_extractable"]) / len(r["gold_text"])
                                       for r in rows if r["gold_text"]])), 3),
        "vs_gold_text":       {m: agg("vs_text", m) for m in ("recall", "precision", "f1")},
        "vs_gold_extractable": {m: agg("vs_extractable", m) for m in ("recall", "precision", "f1")},
        "gate_graph_beats_rec_units_f1_extractable":
            (agg("vs_extractable", "f1")["graph"] > agg("vs_extractable", "f1")["rec_units"]
             if "graph" in ARMS else None),
        "gate_per_patient_spread_min": (min(paired) if paired else None),
        "gate_graph_beats_hierarchical_f1_extractable":
            (agg("vs_extractable", "f1")["graph"] > agg("vs_extractable", "f1")["hierarchical"]
             if "graph" in ARMS and "hierarchical" in ARMS else None),
        "gate_graph_vs_hierarchical_spread_min": (min(paired_hier) if paired_hier else None),
        "per_case": rows,
    }
    out_f.parent.mkdir(parents=True, exist_ok=True)
    out_f.write_text(json.dumps(rep, indent=1))
    print("\n=== action coverage (mechanical F1 vs the frozen action reference) ===")
    print(f"cases {len(rows)} | k {args.k} | extraction covers {rep['extraction_coverage']:.0%} of gold_text")
    for denom in ("vs_gold_text", "vs_gold_extractable"):
        print(f"\n{denom}:")
        print(f"  {'arm':10s} {'recall':>8} {'precision':>10} {'f1':>8}")
        for a in ARMS:
            print(f"  {a:10s} {rep[denom]['recall'][a]:>8.3f} {rep[denom]['precision'][a]:>10.3f} "
                  f"{rep[denom]['f1'][a]:>8.3f}")
    print(f"\nGATE graph>rec_units    on F1 (vs extractable): {rep['gate_graph_beats_rec_units_f1_extractable']} "
          f"| per-patient paired min {rep['gate_per_patient_spread_min']}")
    print(f"GATE graph>hierarchical on F1 (vs extractable): {rep['gate_graph_beats_hierarchical_f1_extractable']} "
          f"| per-patient paired min {rep['gate_graph_vs_hierarchical_spread_min']}")
    print(f"wrote {out_f}")
    drv.close()


def run_with_argv(argv, backend=None):
    """Drive the same arms from another module with a different reader backend.

    `argv` is a full argv list for main() (argv[0] is the program name); `backend` is any object
    with .generate(prompt, json_schema) -> dict. The local reader ladder passes its own loopback
    backend and replaces `_reader_identity`, so its cache keys carry the local weights id."""
    global _BACKEND
    if backend is not None:
        _BACKEND = backend
    sys.argv = list(argv)
    return main()


def _write_freeze() -> None:
    R2DIR.mkdir(parents=True, exist_ok=True)
    if FREEZE.exists():
        return
    FREEZE.write_text(json.dumps({
        "schema": "r2_m3_freeze_v1", "protocol": R.PROTOCOL,
        "estimand": "action-coverage readout; the primary contrast declared before scoring is "
                    "hash_index vs reranked, with graph retained as an implementation-invariance "
                    "control",
        "reader": {"seat": SEAT, "model_id": MODEL_ID, "transport": f"bedrock {TRANSPORT}",
                   "service_tier": "flex", "temperature": 0,
                   "schema": "READER_SCHEMA_M3 (hardened READER_SCHEMA)",
                   "max_tokens": READER_CAP, "identity": READER_IDENTITY},
        "arms": ["chunks", "rec_units", "reranked", "hierarchical", "vec_meta",
                 "graph", "hash_index"],
        "gold": str(GOLD_F.relative_to(ROOT)),
        "cand": str(CAND_F.relative_to(ROOT)),
        "k": 20, "scope": "recommendation", "excerpt_cap": EXCERPT_CAP,
        "units": "the unit-correction rule and the value-parse / interval-firing rule, both "
                 "implemented in this module",
        "vectors": {
            "queries": str(QCACHE.relative_to(ROOT)),
            "recs": str(CORPUS_RECS_NPZ.relative_to(ROOT)) + " via the dense-recommendation "
                    "side-car; any embedding endpoint is REFUSED",
            "chunks_and_hierarchical": "Neo4j chunk_embedding_local and "
                                       "recommendation_embedding_local vector indexes, holding the "
                                       "SAME local Qwen3-Embedding-8B vectors",
            "encoder": "Qwen3-Embedding-8B local (WEIGHTS_PIN.json)"},
        "rerank": {"model": "bge-reranker-v2-m3 (local CrossEncoder)",
                   "cache": str(RERANK_CACHE.relative_to(ROOT)),
                   "note": "pair scores keyed on (query, passage); same queries and pool, so the "
                           "cache is complete"},
        "reader_cache": str(READER_CACHE.relative_to(ROOT)),
        "probe": {"n_cases": PROBE_N, "gate": "all reader calls conformant, "
                  "nonempty pred sets, then full run"},
        "budget": {"ceiling_usd": R.BUDGET_USD,
                   "note": "runner refuses new paid calls at ledger >= ceiling"},
        "frozen_on": time.strftime("%Y-%m-%d")}, indent=1))
    print(f"[reader] wrote {FREEZE.relative_to(ROOT)}")


def _run(limit: int, out_name: str, gold_rule: str = "primary",
         extra: list[str] | None = None, rule_reader: bool = False) -> Path:
    _require_local_vector_indexes()
    out = R2DIR / out_name
    argv = ["action_reader",
            "--gold", str(GOLD_F),
            "--cand", str(CAND_F),
            "--out", str(out),
            "--all-arms", "--k", "20", "--scope", "recommendation",
            "--emb-cache", str(QCACHE),
            "--rerank-cache", str(RERANK_CACHE),
            "--reader-cache", str(READER_CACHE)]
    if rule_reader:
        argv = argv[:-2] + ["--reader", "rule"]   # drop the reader cache; no model backend
    if extra:
        argv += extra
    if gold_rule != "primary":
        argv += ["--gold-rule", gold_rule]
    if limit:
        argv += ["--limit", str(limit)]
    print(f"[reader] reader = {READER_IDENTITY}; ledger at ${R._spent:.2f}/{R.BUDGET_USD}")
    t0 = time.time()
    run_with_argv(argv)
    print(f"[reader] wall {time.time() - t0:.0f}s -> {out.name}; ledger ${R._spent:.2f}")
    return out


def cli() -> None:
    """probe / run entry point for the Bedrock reader."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "run"])
    ap.add_argument("--gold-rule", dest="gold_rule", default="primary",
                    choices=["primary", "unanimous", "strict2"],
                    help="aggregation-rule variant: scoring changes, reader prompts do not, so the "
                         "shared reader cache makes non-primary runs $0")
    ap.add_argument("--variant", default=None,
                    choices=["rulefull", "pool50", "pool100", "tok600", "scopeall"],
                    help="the declared endpoint / scope / budget sensitivity variants; the reader "
                         "cache is shared, so only genuinely new prompts bill")
    a = ap.parse_args()
    _write_freeze()
    if a.cmd == "probe":
        out = _run(PROBE_N, "pop_fair_completeness_m3_kimi_probe.json")
        rep = json.loads(out.read_text())
        n_nonempty = sum(1 for r in rep["per_case"] for arm, p in r["pred"].items() if p)
        doc = {"n_cases": PROBE_N, "nonempty_pred_sets": n_nonempty,
               "reader_identity": READER_IDENTITY,
               "conformance": "OK" if n_nonempty else "DEGENERATE: do NOT run full",
               "ledger_usd": round(R._spent, 2),
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        PROBE_P.write_text(json.dumps(doc, indent=1))
        print(json.dumps(doc, indent=1))
        return
    if not PROBE_P.exists():
        raise SystemExit(f"probe first: {PROBE_P.name} missing")
    if json.loads(PROBE_P.read_text())["conformance"] != "OK":
        raise SystemExit("probe was DEGENERATE: refusing the full run")
    if a.variant:
        spec = {"rulefull": ([], True), "pool50": (["--rerank-pool", "50"], False),
                "pool100": (["--rerank-pool", "100"], False),
                "tok600": (["--token-budget", "600"], False),
                "scopeall": (["--scope", "all"], False)}[a.variant]
        # NB --scope appears twice for scopeall; argparse keeps the LAST occurrence
        _run(0, f"pop_fair_completeness_m3_kimi_{a.variant}.json",
             extra=spec[0], rule_reader=spec[1])
        return
    suffix = "" if a.gold_rule == "primary" else f"_{a.gold_rule}"
    _run(0, f"pop_fair_completeness_m3_kimi{suffix}.json", a.gold_rule)


if __name__ == "__main__":
    cli()
