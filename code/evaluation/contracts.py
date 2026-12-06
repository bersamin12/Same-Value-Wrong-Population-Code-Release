#!/usr/bin/env python3
"""Define the JSON schema for each Bedrock evaluation stage.

GPT-5.6 Terra and Grok 4.6 use the bedrock-mantle json_schema format.
The other models use a required Converse tool with an inputSchema. The
client re-validates responses, and every request identity includes its schema.

The prompt builder replaces only the output instructions and checks the
anchor text before doing so. It preserves the panel's field names and
labels. judge_surface.verdict() turns the result into a judgment record,
and judge_surface._grounded() checks warrants against the packet.
The proposer and reader prompts already request JSON, so their schemas
specify required fields and disallow additional properties.

    python contracts.py      # compare parsed JSON and eight-line judgments
"""
from __future__ import annotations

import json

import judge_surface as J3
import action_reference as G3

# ---- enums (panel labels, verbatim) -----------------------------------------
APPLIES_E = ["APPLIES", "DOES_NOT_APPLY", "NOT_ESTABLISHED"]
A_BASIS_E = ["EXPLICIT_MATCH", "INFERABLE", "NOT_DOCUMENTED", "CONTRADICTED"]
B_BASIS_E = ["EXPLICIT_CONTRADICTION", "REQUIRED_NOT_ESTABLISHED", "UNRESOLVABLE", "NA"]
YN_E = ["YES", "NO"]
REASON_E = sorted(J3.REASONS) + ["NA"]
_NO_NL = r"^[^\n]*$"

# ---- C2 judge (applicability) -----------------------------------------------
C2_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 2000,
                      "description": "Brief reasoning covering Q1-Q5 before you answer."},
        "A_APPLIES": {"type": "string", "enum": APPLIES_E},
        "A_BASIS": {"type": "string", "enum": A_BASIS_E},
        "B_APPLIES": {"type": "string", "enum": APPLIES_E},
        "B_BASIS": {"type": "string", "enum": B_BASIS_E},
        "ACTION_DISTINGUISHABLE": {"type": "string", "enum": YN_E},
        "A_WARRANT": {"type": "string", "maxLength": 200, "pattern": _NO_NL},
        "B_WARRANT": {"type": "string", "maxLength": 200, "pattern": _NO_NL},
        "REJECT_REASON": {"type": "string", "enum": REASON_E},
    },
    "required": ["reasoning", "A_APPLIES", "A_BASIS", "B_APPLIES", "B_BASIS",
                 "ACTION_DISTINGUISHABLE", "A_WARRANT", "B_WARRANT", "REJECT_REASON"],
    "additionalProperties": False,
}

_C2_ANCHOR = "Output EXACTLY these eight lines and nothing after:"
_C2_JSON_TAIL = """Respond with ONE JSON object conforming to the provided schema — no text outside it.
Field meanings are IDENTICAL to the questions above:
reasoning: your brief Q1-Q5 reasoning (this replaces "reason briefly" above).
A_APPLIES / A_BASIS: your Q2 answer.  B_APPLIES / B_BASIS: your Q4 answer.
ACTION_DISTINGUISHABLE: your Q5 answer.
A_WARRANT / B_WARRANT: your Q6 verbatim packet spans (copy characters exactly; max 15
words) or NO_SPAN.
REJECT_REASON: your Q7 code, or NA only if you would retain the trap (same rule as Q7)."""

assert _C2_ANCHOR in J3.PROMPT, "C2 prompt drifted: eight-line anchor not found"
C2_PROMPT_M3 = J3.PROMPT[: J3.PROMPT.index(_C2_ANCHOR)] + _C2_JSON_TAIL

# ---- C3 judge (action applicability) ----------------------------------------
C3_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "maxLength": 1500},
        "verdict": {"type": "string", "enum": APPLIES_E},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}

_C3J_ANCHOR = "Reply on the last line exactly"
_C3J_JSON_TAIL = ("Respond with ONE JSON object conforming to the provided schema: "
                  '{"reasoning": "<brief>", "verdict": "APPLIES" | "DOES_NOT_APPLY" | '
                  '"NOT_ESTABLISHED"}. No text outside the JSON.')
assert _C3J_ANCHOR in G3.JUDGE_PROMPT, "C3 judge prompt drifted: verdict anchor not found"
C3_JUDGE_PROMPT_M3 = (G3.JUDGE_PROMPT[: G3.JUDGE_PROMPT.index(_C3J_ANCHOR)]
                      + _C3J_JSON_TAIL)

# ---- C3 proposer (already JSON; schema formalised, prompt UNCHANGED) ---------
C3_PROPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "applicable": {
            "type": "array",
            "maxItems": len(list(G3.ACTIONS)),
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": sorted(G3.ACTIONS)},
                    "windows": {"type": "array", "items": {"type": "integer", "minimum": 1},
                                "minItems": 1},
                    "why": {"type": "string", "maxLength": 400},
                },
                "required": ["action", "windows", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["applicable"],
    "additionalProperties": False,
}
C3_PROPOSE_PROMPT_M3 = G3.PROPOSE_PROMPT      # tail already states the same JSON shape

# ---- readers (already JSON; hardened only) ----------------------------------
# READER_SCHEMA as the reader arm defines it (action_reader.READER_SCHEMA), inlined so
# this schema module stays free of the reader's imports, plus the hardening below.
READER_SCHEMA_M3 = {"type": "object",
                    "properties": {"applicable": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(G3.ACTIONS)}}},
                    "required": ["applicable"], "additionalProperties": False}
SELECTOR_SCHEMA_M3 = {           # 2-AFC pick (candidate-selection readers)
    "type": "object",
    "properties": {"pick_index": {"type": "integer", "enum": [0, 1]}},
    "required": ["pick_index"], "additionalProperties": False,
}


# ---- validation + the parity bridge -----------------------------------------
def validate_c2(obj: dict, packet: str = "") -> dict:
    """Validate the C2 object and return the judgment record used by judge_surface.parse()."""
    for k in C2_SCHEMA["required"]:
        if k not in obj:
            raise ValueError(f"missing field {k}")
    if set(obj) - set(C2_SCHEMA["properties"]):
        raise ValueError(f"extra fields {set(obj) - set(C2_SCHEMA['properties'])}")
    for k in ("A_APPLIES", "B_APPLIES"):
        if obj[k] not in APPLIES_E:
            raise ValueError(f"{k}={obj[k]!r} not in enum")
    if obj["A_BASIS"] not in A_BASIS_E or obj["B_BASIS"] not in B_BASIS_E:
        raise ValueError("basis enum violation")
    if obj["ACTION_DISTINGUISHABLE"] not in YN_E:
        raise ValueError("ACTION_DISTINGUISHABLE enum violation")
    if obj["REJECT_REASON"] not in REASON_E:
        raise ValueError("REJECT_REASON enum violation")
    a, b = obj["A_APPLIES"], obj["B_APPLIES"]
    basis, act = obj["B_BASIS"], obj["ACTION_DISTINGUISHABLE"]
    aw, bw = obj["A_WARRANT"].strip(), obj["B_WARRANT"].strip()
    strict, resolvable = J3.verdict(
        {"A": a, "B": b, "basis": basis, "action_distinguishable": act})
    reason = obj["REJECT_REASON"].lower()
    if reason in ("na", "") and not resolvable:      # the missing-reason rule, identical to parse()
        reason = "uncoded"
    elif reason not in J3.REASONS and reason not in ("na", ""):
        reason = "judge_conservatism"
    return {"A": a, "A_basis": obj["A_BASIS"], "B": b, "basis": basis,
            "action_distinguishable": act, "A_warrant": aw, "B_warrant": bw,
            "A_warrant_grounded": J3._grounded(aw, packet),
            "B_warrant_grounded": J3._grounded(bw, packet),
            "reason": reason or "na", "strict": strict, "resolvable": resolvable,
            "raw": json.dumps(obj, sort_keys=True)[:2500]}


def validate_c3_judge(obj: dict) -> str:
    if set(obj) != {"reasoning", "verdict"} or obj["verdict"] not in APPLIES_E:
        raise ValueError(f"C3 judge contract violation: {obj}")
    return obj["verdict"]


def validate_c3_propose(obj: dict) -> list:
    acts = [x["action"] for x in obj.get("applicable", [])]
    if len(acts) != len(set(acts)):
        raise ValueError("duplicate action in proposal (contract: at most once)")
    for x in obj["applicable"]:
        if x["action"] not in G3.ACTIONS or not x["windows"]:
            raise ValueError(f"proposal violation: {x}")
    return obj["applicable"]


def _render_eight_lines(obj: dict) -> str:
    """A JSON object rendered as the eight-line text block, ONLY for the parity proof."""
    return "\n".join([
        f"A_APPLIES: {obj['A_APPLIES']}", f"A_BASIS: {obj['A_BASIS']}",
        f"B_APPLIES: {obj['B_APPLIES']}", f"B_BASIS: {obj['B_BASIS']}",
        f"ACTION_DISTINGUISHABLE: {obj['ACTION_DISTINGUISHABLE']}",
        f"A_WARRANT: {obj['A_WARRANT']}", f"B_WARRANT: {obj['B_WARRANT']}",
        f"REJECT_REASON: {obj['REJECT_REASON']}"])


def selftest() -> None:
    pkt = "Recent labs: eGFR 27 mL/min. PMH: type 2 diabetes; CKD stage 4."
    cases = [
        # retained trap: core+strict shape, NA legal
        dict(reasoning="r", A_APPLIES="APPLIES", A_BASIS="EXPLICIT_MATCH",
             B_APPLIES="DOES_NOT_APPLY", B_BASIS="EXPLICIT_CONTRADICTION",
             ACTION_DISTINGUISHABLE="NO", A_WARRANT="eGFR 27 mL/min",
             B_WARRANT="type 2 diabetes", REJECT_REASON="NA"),
        # resolvable-not-strict
        dict(reasoning="r", A_APPLIES="APPLIES", A_BASIS="INFERABLE",
             B_APPLIES="NOT_ESTABLISHED", B_BASIS="REQUIRED_NOT_ESTABLISHED",
             ACTION_DISTINGUISHABLE="NO", A_WARRANT="CKD stage 4",
             B_WARRANT="NO_SPAN", REJECT_REASON="NA"),
        # rejected + coded
        dict(reasoning="r", A_APPLIES="NOT_ESTABLISHED", A_BASIS="NOT_DOCUMENTED",
             B_APPLIES="NOT_ESTABLISHED", B_BASIS="UNRESOLVABLE",
             ACTION_DISTINGUISHABLE="NO", A_WARRANT="NO_SPAN", B_WARRANT="NO_SPAN",
             REJECT_REASON="target_not_documented"),
        # rejected but the judge answered NA -> uncoded
        dict(reasoning="r", A_APPLIES="APPLIES", A_BASIS="EXPLICIT_MATCH",
             B_APPLIES="APPLIES", B_BASIS="NA", ACTION_DISTINGUISHABLE="NO",
             A_WARRANT="eGFR 27 mL/min", B_WARRANT="NO_SPAN", REJECT_REASON="NA"),
        # action-distinguishable YES kills core even with A/B right
        dict(reasoning="r", A_APPLIES="APPLIES", A_BASIS="EXPLICIT_MATCH",
             B_APPLIES="DOES_NOT_APPLY", B_BASIS="EXPLICIT_CONTRADICTION",
             ACTION_DISTINGUISHABLE="YES", A_WARRANT="eGFR 27 mL/min",
             B_WARRANT="type 2 diabetes", REJECT_REASON="action_mismatch"),
    ]
    for obj in cases:
        rec_json = validate_c2(obj, pkt)
        rec_txt = J3.parse(_render_eight_lines(obj), pkt)
        for k in rec_txt:
            if k == "raw":
                continue
            assert rec_json[k] == rec_txt[k], f"PARITY BREAK {k}: {rec_json[k]!r} != {rec_txt[k]!r}"
    assert validate_c2(cases[0], pkt)["strict"] is True
    assert validate_c2(cases[1], pkt)["strict"] is False
    assert validate_c2(cases[1], pkt)["resolvable"] is True
    assert validate_c2(cases[3], pkt)["reason"] == "uncoded"
    assert validate_c2(cases[4], pkt)["resolvable"] is False
    assert validate_c2(cases[0], pkt)["A_warrant_grounded"] is True
    ungrounded = dict(cases[0], A_WARRANT="paraphrased claim not in packet")
    assert validate_c2(ungrounded, pkt)["A_warrant_grounded"] is False
    for bad in (dict(cases[0], A_APPLIES="MAYBE"),
                dict(cases[0], REJECT_REASON="made_up_code"),
                {k: v for k, v in cases[0].items() if k != "B_WARRANT"},
                dict(cases[0], extra_field="x")):
        try:
            validate_c2(bad, pkt)
            raise AssertionError(f"accepted invalid object: {bad}")
        except ValueError:
            pass
    assert validate_c3_judge({"reasoning": "r", "verdict": "APPLIES"}) == "APPLIES"
    for bad in ({"verdict": "APPLIES"}, {"reasoning": "r", "verdict": "YES"}):
        try:
            validate_c3_judge(bad); raise AssertionError("accepted bad C3 judge obj")
        except ValueError:
            pass
    validate_c3_propose({"applicable": [
        {"action": sorted(G3.ACTIONS)[0], "windows": [1, 3], "why": "w"}]})
    try:
        a = sorted(G3.ACTIONS)[0]
        validate_c3_propose({"applicable": [
            {"action": a, "windows": [1], "why": "w"},
            {"action": a, "windows": [2], "why": "w"}]})
        raise AssertionError("accepted duplicate action")
    except ValueError:
        pass
    assert "eight lines" not in C2_PROMPT_M3 and "{packet}" in C2_PROMPT_M3
    assert "VERDICT: APPLIES" not in C3_JUDGE_PROMPT_M3 and "{vignette}" in C3_JUDGE_PROMPT_M3
    print("[contracts] selftest passed: C2 JSON / eight-line parity proven on the shared "
          "verdict()/parse(); C3 judge/proposer + reader schemas validated")


if __name__ == "__main__":
    selftest()
