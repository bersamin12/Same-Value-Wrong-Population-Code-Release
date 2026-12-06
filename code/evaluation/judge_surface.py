#!/usr/bin/env python3
"""Render the D2 case packet and apply the panel's retention rules.

PROMPT asks which recommendations apply when A and B use the same threshold
for different populations. packet() renders the record shown to judges,
parse() reads eight-line responses, and verdict() derives retention from
the recorded labels.
_grounded() checks each warrant against the packet.

The reference panel used the enriched version. packet_enriched() adds care
setting, uncapped history and medication lines, doses, and derived values.
The enriched prompt includes clauses for care setting, derived values, and
combined blood pressure. validate_c2_enriched() checks the response using
the reason enum that includes care_setting_mismatch.

    python judge_surface.py       # runs selftest()
"""
from __future__ import annotations

import collections
import copy
import json
import re
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]

# FROZEN_INPUTS (produced by the benchmark-construction run; not distributed)
#   reports/m3/mimic/enrich_sidecar_mimic.json   per-record care-setting / dose side-car
#   reports/m3/eicu/enrich_sidecar_eicu.json     per-case care-setting / dose side-car
SIDE_MIMIC = ROOT / "reports/m3/mimic/enrich_sidecar_mimic.json"
SIDE_EICU = ROOT / "reports/m3/eicu/enrich_sidecar_eicu.json"

REASONS = ("schema_overmatch", "target_not_documented", "absent_population", "temporal_med_context",
           "action_mismatch", "extraction_error", "rec_ambiguity", "judge_conservatism")

PROMPT = """You are judging whether a clinical recommendation applies to a specific patient, for a benchmark that
tests POPULATION reasoning. Two recommendations state the SAME numeric threshold but are written for DIFFERENT
populations. Judge ONLY from the recommendation PROSE and the PATIENT PACKET.

IMPORTANT — the packet is the whole world. "Not documented in the packet" is NOT the same as "the patient does not
have it". Distinguish those two cases explicitly below; do not assert facts about the patient beyond the packet.

PATIENT PACKET:
{packet}

RECOMMENDATION A (target) — population: {c_pop}
  action: {c_action} | value: {c_cmp} {c_val} {c_unit}
  text: {c_text}

RECOMMENDATION B (foil; SAME threshold, DIFFERENT population) — population: {f_pop}
  action: {f_action} | value: {f_cmp} {f_val} {f_unit}
  text: {f_text}

Reason briefly, then answer:
Q1 predicate: does the patient's value satisfy the shared threshold?
Q2 target population: is the patient in A's population, and on what basis?
   EXPLICIT_MATCH (a packet span states the qualifying condition outright)
   INFERABLE (no span states it, but packet findings make it a routine clinical inference — say what you inferred
     it FROM; this is NOT the same as documented)
   NOT_DOCUMENTED (the packet simply does not speak to A's qualifying condition)
   CONTRADICTED (a packet span affirmatively rules the patient OUT of A's population)
Q3 action relevance: is A's action appropriate given the documented context?
Q4 foil basis: on what basis is B excluded? EXPLICIT_CONTRADICTION (the packet affirmatively rules out a condition
   B requires) / REQUIRED_NOT_ESTABLISHED (B requires something the packet simply does not document) /
   UNRESOLVABLE (the packet is too incomplete or ambiguous to tell) / NA (B is not excluded at all).
Q5 action clauses: could A and B be told apart from their ACTION clauses ALONE, WITHOUT reading the populations?
   Answer YES if the actions differ in a way that by itself picks the right one; NO if you would need the
   population to choose. (NO is what makes this a population test.)
Q6 WARRANTS. Quote VERBATIM the packet span you relied on for each side — copy the characters exactly as they
   appear in the packet above, max 15 words. Write NO_SPAN if you relied on no span (which is itself the finding
   for NOT_DOCUMENTED / REQUIRED_NOT_ESTABLISHED). Do not paraphrase and do not quote the recommendation text.
Q7 reason code. If you WOULD retain this as a valid population trap (A applies, B is excluded, and Q5 is NO),
   answer NA. OTHERWISE a code is REQUIRED — pick the single best one:
   target_not_documented (the packet never establishes A's own qualifying condition for this patient)
   schema_overmatch (the pairing is a coarse category match — A's population is narrower than the record supports,
     e.g. "ischemic stroke" matched to any cardiovascular patient)
   absent_population (the substrate simply has no patients of the target population)
   temporal_med_context (timing / medication-exposure / care-phase context needed but not available at this time)
   action_mismatch (the two recommendations differ by action, not population)
   extraction_error (a value/unit/population field looks mis-extracted from the guideline)
   rec_ambiguity (the recommendation prose itself is ambiguous)
   judge_conservatism (defensible either way; you are declining out of caution)

Output EXACTLY these eight lines and nothing after:
A_APPLIES: <APPLIES|DOES_NOT_APPLY|NOT_ESTABLISHED>
A_BASIS: <EXPLICIT_MATCH|INFERABLE|NOT_DOCUMENTED|CONTRADICTED>
B_APPLIES: <APPLIES|DOES_NOT_APPLY|NOT_ESTABLISHED>
B_BASIS: <EXPLICIT_CONTRADICTION|REQUIRED_NOT_ESTABLISHED|UNRESOLVABLE|NA>
ACTION_DISTINGUISHABLE: <YES|NO>
A_WARRANT: <verbatim packet span or NO_SPAN>
B_WARRANT: <verbatim packet span or NO_SPAN>
REJECT_REASON: <one code above, or NA>"""

_L = lambda tag, txt: (re.search(rf"{tag}\s*:\s*([A-Z_a-z]+)", txt or "") or [None, ""])[1].strip()
_LINE = lambda tag, txt: (re.search(rf"{tag}\s*:\s*(.+)", txt or "") or [None, ""])[1].strip()[:160]


def packet(v):
    """Render the judge-visible packet. Labs are trend series (value@days-before-index).
    All fields are at or before the index time declared for the record."""
    lines = []
    labs = v.get("labs") or {}
    if isinstance(labs, dict):
        for _cat, items in labs.items():
            for lab in (items or []):
                rd = lab.get("readings") or []
                vals = ", ".join(f"{r.get('value') if isinstance(r, dict) else r[0]}"
                                 f"@{r.get('days_before_admission') if isinstance(r, dict) else r[1]}d"
                                 for r in rd[:4])
                lines.append(f"{lab.get('name')} ({lab.get('unit','')}): {vals}")
    lab_s = "\n  ".join(lines[:34]) or "(none)"
    eg = (v.get("egfr_estimate") or {}).get("value")
    extra = ""
    if v.get("uacr") is not None or v.get("kdigo"):
        extra = f"\nUACR: {v.get('uacr')}   KDIGO: {json.dumps(v.get('kdigo'))[:120]}"
    return (f"age={v.get('age')} sex={v.get('sex')}\n"
            f"PMH: {('; '.join(v.get('past_medical_history') or []))[:800]}\n"
            f"meds: {('; '.join(v.get('medications_on_admission') or []))[:600]}\n"
            f"cardiometabolic flags: {', '.join(v.get('cm_flags') or []) or 'none'}\n"
            f"eGFR estimate: {eg}{extra}\n"
            f"labs (value@days-before-index):\n  {lab_s}")


def _grounded(span, pkt):
    """Check that a warrant occurs in the packet after normalizing case and whitespace.

    Return None when the judge supplied no warrant to check.
    """
    s = " ".join((span or "").split()).strip().strip('"').lower()
    if not s or s.upper().startswith("NO_SPAN"):
        return None                                  # no claim made -> not a grounding failure
    return s in " ".join((pkt or "").split()).lower()


def verdict(v):
    """Derive strict and resolvable retention from the recorded labels.

    Both require A to apply, B to lack an APPLIES verdict, and the action
    to leave the candidates indistinguishable. Strict retention requires
    EXPLICIT_CONTRADICTION as B's basis. Resolvable retention also accepts
    REQUIRED_NOT_ESTABLISHED. Recomputing from labels lets us re-score the
    cached judgments when the rule changes.
    """
    excluded = (v.get("B") != "APPLIES")
    core = (v.get("A") == "APPLIES" and excluded and v.get("action_distinguishable") == "NO")
    strict = core and v.get("basis") == "EXPLICIT_CONTRADICTION"
    resolvable = core and v.get("basis") in ("EXPLICIT_CONTRADICTION", "REQUIRED_NOT_ESTABLISHED")
    return strict, resolvable


def parse(txt, pkt=""):
    a, b = _L("A_APPLIES", txt).upper(), _L("B_APPLIES", txt).upper()
    abasis, basis = _L("A_BASIS", txt).upper(), _L("B_BASIS", txt).upper()
    act = _L("ACTION_DISTINGUISHABLE", txt).upper()
    aw, bw = _LINE("A_WARRANT", txt), _LINE("B_WARRANT", txt)
    reason = _L("REJECT_REASON", txt).lower()
    strict, resolvable = verdict({"A": a, "B": b, "basis": basis, "action_distinguishable": act})
    # NA is only legal on an item the judge would actually retain. Otherwise the reason is missing, and we
    # record that as such ("uncoded") rather than silently reading it as agreement.
    if reason in ("na", "") and not resolvable:
        reason = "uncoded"
    elif reason not in REASONS and reason not in ("na", ""):
        reason = "judge_conservatism"
    return {"A": a, "A_basis": abasis, "B": b, "basis": basis, "action_distinguishable": act,
            "A_warrant": aw, "B_warrant": bw,
            "A_warrant_grounded": _grounded(aw, pkt), "B_warrant_grounded": _grounded(bw, pkt),
            "reason": reason or "na", "strict": strict, "resolvable": resolvable,
            "raw": (txt or "")[:2500]}                # keep the reasoning; the audit needs it


def majority(accepts: list[bool]) -> bool:
    """The panel rule: >=2 of 3 (strict majority for any odd panel size)."""
    return sum(1 for a in accepts if a) >= (len(accepts) // 2 + 1)


# ---- retained-set accounting and the declared publication gate ----------------
FROZEN_PARAMS = {"blood_pressure", "systolic_blood_pressure", "ldl_cholesterol", "hba1c", "hemoglobin_a1c"}


def gold_units(per_item, keys):
    """(decisions, pairs, strata, params) covered by a retained key set."""
    pairs = {tuple(per_item[k]["pair"]) for k in keys}
    strata = {tuple(per_item[k]["predicate"] or [per_item[k]["param"], "", str(per_item[k]["value"]), ""])
              for k in keys}
    return len(keys), len(pairs), len(strata), len({per_item[k]["param"] for k in keys})


def publication_gate(per_item, gold_resolvable):
    """The retention gate declared before scoring, evaluated on the packet-resolvable retained set:
    at least 8 recommendation pairs, at least 5 threshold strata, at least 3 parameters beyond the four
    the benchmark was built around, and no single pair contributing more than 30% of retained decisions.
    Returns (gate dict, passed, new_params, top_pair_share)."""
    _dR, pR, sR, _prR = gold_units(per_item, gold_resolvable)
    newp = sorted({per_item[k]["param"] for k in gold_resolvable} - FROZEN_PARAMS)
    topshare = 0.0
    if gold_resolvable:
        pc = collections.Counter(tuple(per_item[k]["pair"]) for k in gold_resolvable)
        topshare = pc.most_common(1)[0][1] / len(gold_resolvable)
    gate = {"pairs>=8": pR >= 8, "strata>=5": sR >= 5, "new_params>=3": len(newp) >= 3,
            "top_pair<=30%": topshare <= 0.30}
    return gate, all(gate.values()), newp, topshare


# ---- enriched judging surface ------------------------------------------------
# contracts.py imports this module for PROMPT / REASONS / verdict / _grounded, so the
# derived constants below resolve contracts on first use rather than at import time.
# That keeps either import order working; the values are built once and cached.
ENRICHED_REASONS = tuple(sorted(set(REASONS) | {"care_setting_mismatch"}))
ENRICHED_REASON_E = sorted(ENRICHED_REASONS) + ["NA"]

_A_PACKET = ('do not assert facts about the patient beyond the packet.\n\nPATIENT PACKET:')
_CLAUSES = """do not assert facts about the patient beyond the packet.

CARE SETTING: the packet begins with a care-setting block (setting on the index day, admission
type, index definition). Recommendations may be directed at a specific care setting (ICU,
hospitalized, outpatient). If A's population is defined by a care setting the block affirmatively
establishes, that can ground EXPLICIT_MATCH; if the block affirmatively places the patient in a
different setting than A requires, that is CONTRADICTED. A setting mismatch that is the DECISIVE
defect of the pairing takes the reject code care_setting_mismatch below.

DERIVED VALUES: packet lines beginning "DERIVED" are computed deterministically from the documented
inputs shown on the same line; treat them as documented values. Never compute, extrapolate, or
derive any value yourself. If a value a recommendation needs has no documented or DERIVED line, it
is not documented.

COMBINED BLOOD-PRESSURE THRESHOLDS: a threshold written S/D (e.g. <130/80 mmHg) compares the
systolic value against S and the diastolic value against D, each against its own bound. Never
average the two and never compare a systolic value against a diastolic bound.

PATIENT PACKET:"""
_A_REASON = ('temporal_med_context (timing / medication-exposure / care-phase context needed '
             'but not available at this time)\n')
_REASON_ADD = (_A_REASON +
               '   care_setting_mismatch (the target recommendation is directed at a different '
               'care setting than this record establishes, and that mismatch is the decisive '
               'defect of the pairing)\n')

_DERIVED: dict[str, Any] = {}


def _contracts():
    import contracts                     # deferred: contracts imports this module
    return contracts


def _build_enriched() -> None:
    """Build the enriched schema and prompt from the base C2 contract (two anchored insertions)."""
    if _DERIVED:
        return
    MC = _contracts()
    schema = copy.deepcopy(MC.C2_SCHEMA)
    schema["properties"]["REJECT_REASON"]["enum"] = ENRICHED_REASON_E
    _chk_a, _chk_b = copy.deepcopy(MC.C2_SCHEMA), copy.deepcopy(schema)
    _chk_a["properties"]["REJECT_REASON"].pop("enum")
    _chk_b["properties"]["REJECT_REASON"].pop("enum")
    assert json.dumps(_chk_a, sort_keys=True) == json.dumps(_chk_b, sort_keys=True), \
        "the enriched schema must differ from the base schema by the REJECT_REASON enum ONLY"
    assert MC.C2_PROMPT_M3.count(_A_PACKET) == 1, "packet anchor drifted in the base prompt"
    assert MC.C2_PROMPT_M3.count(_A_REASON) == 1, "reason-code anchor drifted in the base prompt"
    _DERIVED["ENRICHED_C2_SCHEMA"] = schema
    _DERIVED["C2_PROMPT_M3_ENRICHED"] = (MC.C2_PROMPT_M3
                                         .replace(_A_PACKET, _CLAUSES)
                                         .replace(_A_REASON, _REASON_ADD))


def __getattr__(name):                   # PEP 562: resolve the derived constants on first access
    if name in ("ENRICHED_C2_SCHEMA", "C2_PROMPT_M3_ENRICHED"):
        _build_enriched()
        return _DERIVED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def validate_c2_enriched(obj: dict, packet: str = "") -> dict:
    """Validate a response against the enriched C2 schema and reason enum.

    Return the same judgment record as parse(). Map unknown reason codes to
    judge_conservatism and missing reasons on rejected items to uncoded.
    """
    MC = _contracts()
    _ENRICHED_C2_SCHEMA = __getattr__("ENRICHED_C2_SCHEMA")
    for k in _ENRICHED_C2_SCHEMA["required"]:
        if k not in obj:
            raise ValueError(f"missing field {k}")
    if set(obj) - set(_ENRICHED_C2_SCHEMA["properties"]):
        raise ValueError(f"extra fields {set(obj) - set(_ENRICHED_C2_SCHEMA['properties'])}")
    for k in ("A_APPLIES", "B_APPLIES"):
        if obj[k] not in MC.APPLIES_E:
            raise ValueError(f"{k}={obj[k]!r} not in enum")
    if obj["A_BASIS"] not in MC.A_BASIS_E or obj["B_BASIS"] not in MC.B_BASIS_E:
        raise ValueError("basis enum violation")
    if obj["ACTION_DISTINGUISHABLE"] not in MC.YN_E:
        raise ValueError("ACTION_DISTINGUISHABLE enum violation")
    if obj["REJECT_REASON"] not in ENRICHED_REASON_E:
        raise ValueError("REJECT_REASON enum violation")
    a, b = obj["A_APPLIES"], obj["B_APPLIES"]
    basis, act = obj["B_BASIS"], obj["ACTION_DISTINGUISHABLE"]
    aw, bw = obj["A_WARRANT"].strip(), obj["B_WARRANT"].strip()
    strict, resolvable = verdict(
        {"A": a, "B": b, "basis": basis, "action_distinguishable": act})
    reason = obj["REJECT_REASON"].lower()
    if reason in ("na", "") and not resolvable:      # the missing-reason rule, identical to parse()
        reason = "uncoded"
    elif reason not in ENRICHED_REASONS and reason not in ("na", ""):
        reason = "judge_conservatism"
    return {"A": a, "A_basis": obj["A_BASIS"], "B": b, "basis": basis,
            "action_distinguishable": act, "A_warrant": aw, "B_warrant": bw,
            "A_warrant_grounded": _grounded(aw, packet),
            "B_warrant_grounded": _grounded(bw, packet),
            "reason": reason or "na", "strict": strict, "resolvable": resolvable,
            "raw": json.dumps(obj, sort_keys=True)[:2500]}


# ---- derivations (displayed inputs only, under the packet display caps) -------
def _displayed_labs(v: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    labs = v.get("labs") or {}
    if not isinstance(labs, dict):
        return out
    for _cat, items in labs.items():
        for lab in (items or []):
            readings = []
            for r in (lab.get("readings") or [])[:4]:
                value = r.get("value") if isinstance(r, dict) else r[0]
                days = r.get("days_before_admission") if isinstance(r, dict) else r[1]
                try:
                    readings.append((float(value), float(days)))
                except (TypeError, ValueError):
                    continue
            out.append({"name": str(lab.get("name") or ""), "unit": str(lab.get("unit") or ""),
                        "readings": readings})
            if len(out) >= 34:
                return out
    return out


def _find(labs, *needles, forbid=()):
    for lab in labs:
        name = lab["name"].lower()
        if any(n in name for n in needles) and not any(f in name for f in forbid):
            return lab
    return None


def derive_ldl_change(v: Mapping[str, Any]) -> str | None:
    labs = _displayed_labs(v)
    ldl = _find(labs, "ldl")
    if ldl is None or len(ldl["readings"]) < 2:
        return None
    earliest = max(ldl["readings"], key=lambda r: r[1])
    latest = min(ldl["readings"], key=lambda r: r[1])
    if earliest[1] == latest[1] or earliest[0] <= 0:
        return None
    pct = (earliest[0] - latest[0]) / earliest[0] * 100.0
    direction = "reduction" if pct >= 0 else "increase"
    unit = ldl["unit"] or "mg/dL"
    return (f"DERIVED ldl_cholesterol_change: {abs(pct):.1f}% {direction} "
            f"(from {earliest[0]:g} {unit} @{earliest[1]:g}d to {latest[0]:g} {unit} "
            f"@{latest[1]:g}d; formula (earlier−later)/earlier×100; inputs are the LDL readings "
            f"listed above)")


def derive_friedewald_ldl(v: Mapping[str, Any]) -> str | None:
    labs = _displayed_labs(v)
    if _find(labs, "ldl") is not None:
        return None
    tc = _find(labs, "total cholesterol", "cholesterol, total", forbid=("hdl", "ldl", "vldl", "non-"))
    hdl = _find(labs, "hdl")
    tg = _find(labs, "triglycer")
    if not (tc and hdl and tg) or not (tc["readings"] and hdl["readings"] and tg["readings"]):
        return None
    tc_v, tc_d = min(tc["readings"], key=lambda r: r[1])
    hdl_v, hdl_d = min(hdl["readings"], key=lambda r: r[1])
    tg_v, tg_d = min(tg["readings"], key=lambda r: r[1])
    if tg_v > 400:
        return ("DERIVED ldl_cholesterol: not computable (Friedewald invalid: "
                f"triglycerides {tg_v:g} mg/dL > 400)")
    ldl_v = tc_v - hdl_v - tg_v / 5.0
    return (f"DERIVED ldl_cholesterol (Friedewald estimate): {ldl_v:.0f} mg/dL "
            f"(TC {tc_v:g}@{tc_d:g}d − HDL {hdl_v:g}@{hdl_d:g}d − TG {tg_v:g}@{tg_d:g}d/5; "
            "estimate only; inputs shown in labs above)")


_AGE_BAND = re.compile(r"(\d+)\s*[-–]\s*(\d+)")


def _age_years(v: Mapping[str, Any]) -> tuple[float, str] | None:
    raw = str(v.get("age") or "")
    m = _AGE_BAND.search(raw)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return (lo + hi) / 2, f"band midpoint {(lo + hi) / 2:g}"
    m = re.search(r">\s*(\d+)", raw)
    if m:
        return float(m.group(1)) + 1, f"top-coded, taken as {int(m.group(1)) + 1}"
    m = re.search(r"(\d+)", raw)
    if m:
        return float(m.group(1)), "as documented"
    return None


def derive_crcl(v: Mapping[str, Any], weight_kg: float | None) -> str | None:
    """Cockcroft-Gault; ONLY when side-car weight exists and creatinine + age + sex are shown."""
    if not weight_kg:
        return None
    age = _age_years(v)
    sex = str(v.get("sex") or "").lower()
    if age is None or sex not in ("male", "female", "m", "f"):
        return None
    labs = _displayed_labs(v)
    scr = _find(labs, "creatinine, serum", "creatinine", forbid=("urine", "clearance", "ratio"))
    if not scr or not scr["readings"]:
        return None
    scr_v, scr_d = min(scr["readings"], key=lambda r: r[1])
    if scr_v <= 0:
        return None
    crcl = (140 - age[0]) * weight_kg / (72 * scr_v)
    if sex.startswith("f"):
        crcl *= 0.85
    return (f"DERIVED creatinine_clearance (Cockcroft-Gault): {crcl:.0f} mL/min "
            f"(age {age[0]:g} y [{age[1]}], weight {weight_kg:g} kg, SCr {scr_v:g} mg/dL "
            f"@{scr_d:g}d{', ×0.85 female' if sex.startswith('f') else ''}; estimate only)")


# ---- care-setting / context / medication lines --------------------------------
def _mimic_header(sc: Mapping[str, Any] | None) -> list[str]:
    lines = []
    in_adm = bool(sc and sc.get("index_in_admission"))
    if not in_adm:
        lines.append("care setting: outpatient/ambulatory at the index draw — the qualifying lab "
                     "was NOT drawn during any hospital admission (hospital-wide EHR record).")
    else:
        if sc.get("icu_on_index_day"):
            setting = (f"in an intensive care unit on the index day "
                       f"({sc.get('unit_on_index_day') or 'ICU'})")
        elif sc.get("unit_on_index_day"):
            setting = f"on a hospital ward on the index day ({sc['unit_on_index_day']})"
        else:
            setting = "hospital inpatient; unit on the index day not recorded"
        lines.append(f"care setting: inpatient hospital admission (hospital-wide EHR); {setting}.")
        if sc.get("any_icu_this_admission") and not sc.get("icu_on_index_day"):
            lines.append("care note: this admission included intensive-care time on other days.")
    bits = []
    if sc and sc.get("admission_type"):
        bits.append(f"admission type: {sc['admission_type']}")
    if sc and sc.get("admit_to_index_days") is not None:
        bits.append(f"index day = hospital day {sc['admit_to_index_days'] + 1}"
                    + (f" of {sc['los_days'] + 1}" if sc.get("los_days") is not None else ""))
    if bits:
        lines.append("; ".join(bits) + ".")
    lines.append("index definition: day 0 is the qualifying chemistry draw (the index); "
                 "lab offsets are days before that draw.")
    return lines


def _nhanes_header(v: Mapping[str, Any]) -> list[str]:
    lines = ["care setting: community-dwelling survey participant (NHANES examination; NOT a "
             "hospital or clinic encounter for treatment)."]
    fh = v.get("fasting_duration_hours")
    if fh is not None:
        lines.append(f"fasting duration at the blood draw: {fh:g} hours.")
    lines.append("index definition: day 0 is the survey examination (the index); measurement "
                 "values are from that examination.")
    return lines


def _eicu_header(sc: Mapping[str, Any] | None, v: Mapping[str, Any]) -> list[str]:
    base = str(v.get("care_setting") or "adult intensive care unit")
    ut = sc.get("unittype") if sc else None
    lines = [f"care setting: {base}" + (f" (unit type: {ut})" if ut else "") + "."]
    lines.append("index definition: day 0 is the most recent laboratory measurement of this "
                 "ICU stay; lab offsets are days before it.")
    return lines


def _meds_dosed_line(sc: Mapping[str, Any] | None, cohort: str) -> str | None:
    if not sc:
        return None
    meds = sc.get("meds_dosed") or []
    if not meds:
        return None
    if cohort == "mimic":
        parts, seen = [], set()
        for m in meds:
            sig = (m["drug"], m.get("dose"), m.get("route"), m.get("active_at_index"))
            if sig in seen:
                continue
            seen.add(sig)
            s = m["drug"]
            dose = m.get("dose") or ""
            # MIMIC convention: a prescribed dose value of "0" marks a provider-determined /
            # sliding-scale order. Rendering "Insulin 0 UNIT" reads as zero insulin, so state
            # the convention instead.
            if dose.split()[:1] == ["0"]:
                s += " (dose per protocol/sliding scale)"
            elif dose:
                s += f" {dose}"
            if m.get("route"):
                s += f" {m['route']}"
            if m.get("active_at_index"):
                s += " [active on index day]"
            parts.append(s)
        return ("medication orders started by the index day (dose route; [active on index day] marks "
                "orders spanning day 0): " + "; ".join(parts))
    parts = []
    for m in meds:
        s = m["drugname"]
        if m.get("dosage"):
            s += f" ({m['dosage']})"
        if m.get("prn"):
            s += " PRN"
        parts.append(s)
    return "ICU medication orders (dose as ordered): " + "; ".join(parts)


def _prior_events_line(sc: Mapping[str, Any] | None) -> str | None:
    ev = (sc or {}).get("prior_events") or []
    if not ev:
        return None
    pretty = {"prior_MI": "prior myocardial infarction", "prior_stroke_TIA":
              "prior ischemic stroke or TIA", "PAD": "peripheral arterial disease",
              "prior_PCI": "prior PCI", "prior_CABG": "prior CABG"}
    return ("coded prior events (from ICD diagnoses): "
            + "; ".join(pretty.get(e, e) for e in ev))


def packet_enriched(v: Mapping[str, Any], sc: Mapping[str, Any] | None, cohort: str) -> str:
    body = packet(v)
    # lift the base renderer's silent caps by exact-string replacement
    pmh = "; ".join(v.get("past_medical_history") or [])
    meds = "; ".join(v.get("medications_on_admission") or [])
    if len(pmh) > 800:
        assert body.count(f"PMH: {pmh[:800]}\n") == 1
        body = body.replace(f"PMH: {pmh[:800]}\n", f"PMH: {pmh}\n")
    if len(meds) > 600:
        assert body.count(f"meds: {meds[:600]}\n") == 1
        body = body.replace(f"meds: {meds[:600]}\n", f"meds: {meds}\n")

    if cohort == "mimic":
        header = _mimic_header(sc)
    elif cohort == "eicu":
        header = _eicu_header(sc, v)
    elif cohort == "nhanes":
        header = _nhanes_header(v)   # no side-car: fasting is per-case packet data; survey meds
    else:                            # carry no doses; cm_flags already include event history
        raise ValueError(f"unknown cohort {cohort!r}")
    tail = []
    for line in (_prior_events_line(sc), _meds_dosed_line(sc, cohort),
                 derive_ldl_change(v), derive_friedewald_ldl(v),
                 derive_crcl(v, (sc or {}).get("weight_kg") or (sc or {}).get("admissionweight_kg"))):
        if line:
            tail.append(line)
    return "\n".join(header) + "\n" + body + ("\n" + "\n".join(tail) if tail else "")


_side_cache: dict[str, dict] = {}


def sidecar(cohort: str) -> dict:
    if cohort not in _side_cache:
        p = SIDE_MIMIC if cohort == "mimic" else SIDE_EICU
        doc = json.loads(p.read_text())
        _side_cache[cohort] = doc["patients" if cohort == "mimic" else "cases"]
    return _side_cache[cohort]


# ---- selftest ----------------------------------------------------------------
def selftest() -> None:
    v = {"age": "70-80 years", "sex": "Male",
         "past_medical_history": ["HTN"] * 200, "medications_on_admission": ["Aspirin"] * 120,
         "cm_flags": ["DM"], "egfr_estimate": {"value": 40},
         "labs": {"chem": [
             {"name": "LDL Cholesterol", "unit": "mg/dL",
              "readings": [{"value": 130, "days_before_admission": 90},
                           {"value": 95, "days_before_admission": 2}]},
             {"name": "Creatinine, Serum", "unit": "mg/dL",
              "readings": [{"value": 1.6, "days_before_admission": 0}]}]}}
    sc = {"index_in_admission": True,
          "icu_on_index_day": True, "unit_on_index_day": "Medical Intensive Care Unit (MICU)",
          "any_icu_this_admission": True, "admission_type": "EW EMER.",
          "admit_to_index_days": 3, "los_days": 9, "weight_kg": 68.0,
          "meds_dosed": [{"drug": "Atorvastatin", "dose": "80 mg", "route": "PO",
                          "active_at_index": True},
                         {"drug": "Insulin", "dose": "0 UNIT", "route": "SC",
                          "active_at_index": True}],
          "prior_events": ["prior_MI"]}
    p = packet_enriched(v, sc, "mimic")
    assert "in an intensive care unit on the index day" in p
    assert "hospital day 4 of 10" in p
    assert "DERIVED ldl_cholesterol_change: 26.9% reduction" in p
    assert "DERIVED creatinine_clearance (Cockcroft-Gault): 38 mL/min" in p, p
    assert "Atorvastatin 80 mg PO [active on index day]" in p
    assert "Insulin (dose per protocol/sliding scale) SC [active on index day]" in p
    assert "0 UNIT" not in p
    assert "prior myocardial infarction" in p
    pmh_full = "; ".join(v["past_medical_history"])
    assert f"PMH: {pmh_full}\n" in p, "PMH cap not lifted"
    assert "; ".join(v["medications_on_admission"]) in p, "meds cap not lifted"
    # missing inputs -> no derived line
    v_nold = dict(v, labs={"chem": [v["labs"]["chem"][1]]})
    p2 = packet_enriched(v_nold, dict(sc, weight_kg=None), "mimic")
    assert "DERIVED ldl" not in p2 and "creatinine_clearance" not in p2
    # outpatient-at-index
    p_out = packet_enriched(v, {"index_in_admission": False, "prior_events": [], "meds_dosed": [],
                                "weight_kg": None}, "mimic")
    assert "outpatient/ambulatory at the index draw" in p_out
    assert "admission type" not in p_out and "hospital day" not in p_out
    # eICU header
    p3 = packet_enriched({"age": "67", "sex": "Female", "care_setting": "adult intensive care unit",
                          "labs": {}}, {"unittype": "Med-Surg ICU", "admissionweight_kg": None,
                                        "meds_dosed": []}, "eicu")
    assert "care setting: adult intensive care unit (unit type: Med-Surg ICU)." in p3
    # NHANES header (fasting per-case, no side-car)
    p4 = packet_enriched({"age": "29 years", "sex": "Female", "fasting_duration_hours": 16.85,
                          "labs": {}}, None, "nhanes")
    assert "community-dwelling survey participant" in p4
    assert "fasting duration at the blood draw: 16.85 hours." in p4
    p5 = packet_enriched({"age": "29 years", "sex": "Female", "labs": {}}, None, "nhanes")
    assert "fasting duration" not in p5
    # prompt + schema + validator
    enriched_prompt = __getattr__("C2_PROMPT_M3_ENRICHED")
    assert "care_setting_mismatch (the target recommendation" in enriched_prompt
    assert "CARE SETTING: the packet begins" in enriched_prompt
    assert enriched_prompt.count("{packet}") == 1
    ok = {"reasoning": "r", "A_APPLIES": "DOES_NOT_APPLY", "A_BASIS": "NOT_DOCUMENTED",
          "B_APPLIES": "DOES_NOT_APPLY", "B_BASIS": "REQUIRED_NOT_ESTABLISHED",
          "ACTION_DISTINGUISHABLE": "NO", "A_WARRANT": "NO_SPAN", "B_WARRANT": "NO_SPAN",
          "REJECT_REASON": "care_setting_mismatch"}
    rec = validate_c2_enriched(ok, "packet text")
    assert rec["reason"] == "care_setting_mismatch", rec["reason"]
    # uncoded rule + parity with the base validator on a base-enum object
    base_obj = dict(ok, REJECT_REASON="NA")
    a, b = _contracts().validate_c2(base_obj, "x"), validate_c2_enriched(base_obj, "x")
    a.pop("raw"); b.pop("raw")
    assert a == b, "parity with the base validate_c2 broken on base-enum objects"
    assert b["reason"] == "uncoded"
    bad = copy.deepcopy(ok); bad["REJECT_REASON"] = "made_up_code"
    try:
        validate_c2_enriched(bad, "x")
        raise AssertionError("unknown code accepted")
    except ValueError:
        pass
    # base surface: retention rules and warrant grounding
    assert verdict({"A": "APPLIES", "B": "DOES_NOT_APPLY", "basis": "EXPLICIT_CONTRADICTION",
                    "action_distinguishable": "NO"}) == (True, True)
    assert verdict({"A": "APPLIES", "B": "NOT_ESTABLISHED", "basis": "REQUIRED_NOT_ESTABLISHED",
                    "action_distinguishable": "NO"}) == (False, True)
    assert _grounded("eGFR 27", "labs: eGFR 27 mL/min") is True
    assert _grounded("NO_SPAN", "x") is None
    assert majority([True, True, False]) and not majority([True, False, False])
    print("selftest PASS (packet lines, cap lift, derivations, header variants, prompt anchors, "
          "schema enum-only diff, enriched validator, retention rules)")


if __name__ == "__main__":
    selftest()
