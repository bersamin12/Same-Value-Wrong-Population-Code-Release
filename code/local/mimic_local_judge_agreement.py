#!/usr/bin/env python3
"""Measure agreement with the Bedrock action panel on 60 MIMIC-IV anchors.

Choose actions from 60 distinct patients, balancing the panel's counts
of 0, 1, 2, and 3 APPLIES votes. Three Q4 models on a loopback llama.cpp
server judge the same actions using the original candidate text, support
IDs, and JSON instructions plus the local serialization contract.

Agreement with the frozen Bedrock reference is symmetric. Patient-level
material stays in a private directory. The aggregate output is
reports/m3/mimic/local_judge_agreement/AGGREGATE_RESULTS.json.

    python mimic_local_judge_agreement.py freeze | validate | preflight | run | status
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))

import action_reference as G3  # noqa: E402  (ACTIONS, GLOSS, JUDGE_PROMPT)
import contracts as MC  # noqa: E402  (the structured-output contract for each stage)
import llamacpp_client as LC  # noqa: E402  (loopback transport + pinned runtime)


ROOT = Path(__file__).resolve().parents[2]

# FROZEN_INPUTS (produced by the benchmark-construction and Bedrock judging runs
# hash-pinned below, not distributed)
#   reports/mimic/benchmark/action_candidates.json   case surface (vignette, windows)
#   reports/m3/mimic/pop_fair_gold_votes_m3.json     panel votes, 1,090 case-action units
#   reports/m3/mimic/pop_fair_gold_m3.json           action gold (panel majority)
#   reports/m3/mimic/c3_union.json                   frozen union support ids per action
SOURCE = ROOT / "reports/mimic/benchmark/action_candidates.json"
VOTES = ROOT / "reports/m3/mimic/pop_fair_gold_votes_m3.json"
GOLD = ROOT / "reports/m3/mimic/pop_fair_gold_m3.json"
UNION = ROOT / "reports/m3/mimic/c3_union.json"

SOURCE_HASHES = {
    SOURCE: "02c2408c2795b116f22682e69640d1fcfaaae54aff3cdf54e3753dcc39c01f68",
    VOTES: "8c00f2e5a21dca072471a717317cd1201ad0de255629440f2fbb3a128d4b899a",
    GOLD: "74d833d2415b137ebb85815da1bf2b826e1cebda05ba82a0b31bc3bf4cb0a686",
    UNION: "456146ecf92a3f02be5a9274c33fb1b969c1d377d7715d96275d08112cb31cc8",
}

# Patient-level artifacts: outside the repository, never distributed.
PRIVATE = Path(os.environ["LOCAL_PRIVATE_DIR"])
REPORT = ROOT / "reports/m3/mimic/local_judge_agreement"
SAMPLE = PRIVATE / "sample.local.json"
QUEUE = PRIVATE / "queue.local.jsonl"
REFERENCE = PRIVATE / "reference_votes.local.json"
STATUS = PRIVATE / "execution_status.local.json"
RUN_LOCK = PRIVATE / "runner.lock"
MANIFEST = REPORT / "PROTOCOL_MANIFEST.json"
RESULT = REPORT / "AGGREGATE_RESULTS.json"

# Namespace of this readout: it is part of every logical-request digest, so nothing from
# any other namespace can satisfy a call here.
PROTOCOL = "mimic4/c3/local_q4_judge_agreement/60case/reference_matched/m3_v1"
SELECTION_SEED = "mimic-c3-local-q4-agreement-60-m3-v1"
BOOTSTRAP_SEED = 20260823
JUDGES = ("gemma", "muse", "g9")
REFERENCE_PANEL = ("sonnet5", "terra", "grok46")
LABELS = ("APPLIES", "DOES_NOT_APPLY", "NOT_ESTABLISHED")
STRATA = (0, 1, 2, 3)
PER_STRATUM = 15
EXACT_CASES = 60
EXACT_CALLS = 180
MAX_ATTEMPTS = 6          # at most six physical attempts per logical output
PREFIX_INDEXES = (0, 1)   # split-negative then split-positive
EXPECTED_STRATA = {0: 369, 1: 217, 2: 204, 3: 300}
UNITS = 1090

MODEL_SETTINGS = {
    "gemma": {"context": 32768, "max_tokens": 12288, "reasoning_budget": 8192},
    "muse": {"context": 32768, "max_tokens": 12288, "reasoning_budget": 8192},
    "g9": {"context": 16384, "max_tokens": 4096, "reasoning_budget": 3072},
}

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdict": {"type": "string", "enum": list(LABELS)},
        "reason": {"type": "string", "minLength": 1, "maxLength": 600},
    },
    "required": ["verdict", "reason"],
}


class AgreementError(RuntimeError):
    """A frozen-input, local transport, output, or analysis invariant failed."""


# ---- agreement metrics ------------------------------------------------------
def _safe_ratio(num: float, den: float) -> float | None:
    return num / den if den else None


def binary_agreement(reference: Sequence[bool], candidate: Sequence[bool]) -> dict[str, Any]:
    if len(reference) != len(candidate) or not reference:
        raise AgreementError("binary agreement needs nonempty, equal-length inputs")
    tn = fp = fn = tp = 0
    for ref, cand in zip(reference, candidate):
        if ref and cand:
            tp += 1
        elif ref:
            fn += 1
        elif cand:
            fp += 1
        else:
            tn += 1
    n = len(reference)
    po = (tp + tn) / n
    p_ref = (tp + fn) / n
    p_cand = (tp + fp) / n
    pe_kappa = p_ref * p_cand + (1 - p_ref) * (1 - p_cand)
    kappa = _safe_ratio(po - pe_kappa, 1 - pe_kappa)
    pbar = (p_ref + p_cand) / 2
    pe_ac1 = 2 * pbar * (1 - pbar)
    ac1 = _safe_ratio(po - pe_ac1, 1 - pe_ac1)
    discordant = fp + fn
    if discordant:
        try:
            from scipy.stats import binomtest

            mcnemar_p = float(binomtest(min(fp, fn), discordant, 0.5).pvalue)
        except ImportError:
            tail = sum(math.comb(discordant, i) for i in range(min(fp, fn) + 1)) / 2**discordant
            mcnemar_p = min(1.0, 2 * tail)
    else:
        mcnemar_p = 1.0
    return {
        "n": n,
        "agreement": po,
        "agreement_count": tp + tn,
        "cohen_kappa": kappa,
        "gwet_ac1": ac1,
        "positive_agreement": _safe_ratio(2 * tp, 2 * tp + fp + fn),
        "negative_agreement": _safe_ratio(2 * tn, 2 * tn + fp + fn),
        "retained_jaccard": _safe_ratio(tp, tp + fp + fn),
        "confusion_reference_rows": {
            "reject": {"candidate_reject": tn, "candidate_retain": fp},
            "retain": {"candidate_reject": fn, "candidate_retain": tp},
        },
        "additions": fp,
        "removals": fn,
        "mcnemar_exact_p": mcnemar_p,
    }


def fleiss_kappa_binary(vote_rows: Sequence[Sequence[bool]]) -> float | None:
    if not vote_rows:
        return None
    n_raters = len(vote_rows[0])
    if n_raters < 2 or any(len(row) != n_raters for row in vote_rows):
        raise AgreementError("Fleiss kappa requires a fixed panel with at least two raters")
    counts = [(sum(row), n_raters - sum(row)) for row in vote_rows]
    pbar = sum((pos * pos + neg * neg - n_raters) / (n_raters * (n_raters - 1))
               for pos, neg in counts) / len(counts)
    p_pos = sum(pos for pos, _ in counts) / (len(counts) * n_raters)
    pe = p_pos * p_pos + (1 - p_pos) * (1 - p_pos)
    return _safe_ratio(pbar - pe, 1 - pe)


# ---- frozen universe and anchor selection -----------------------------------
def verify_sources() -> dict[str, str]:
    observed = {}
    for path, expected in SOURCE_HASHES.items():
        if not path.is_file():
            raise AgreementError(f"frozen source is missing: {path}")
        actual = LC._sha_file(path)
        if actual != expected:
            raise AgreementError(f"frozen source drift: {path}")
        observed[str(path.relative_to(ROOT))] = actual
    return observed


def _universe() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[int, int]]:
    """Candidates surface + vote rows (case_key/action/votes) + frozen union ids."""
    verify_sources()
    cases = json.loads(SOURCE.read_text())["cases"]
    by_case = {f'{c["patient_id"]}|{c["param"]}|{c["value"]}': c for c in cases}
    if len(cases) != 420 or len(by_case) != 420:
        raise AgreementError("MIMIC C3 candidates surface is not exactly 420 unique cases")
    vote_doc = json.loads(VOTES.read_text())
    if vote_doc.get("n") != UNITS or len(vote_doc.get("votes", [])) != UNITS:
        raise AgreementError(f"vote universe is not exactly {UNITS} units")
    union = {c["case_key"]: c for c in json.loads(UNION.read_text())["cases"]}
    anchors: list[dict[str, Any]] = []
    strata: collections.Counter[int] = collections.Counter()
    for row in vote_doc["votes"]:
        case = by_case.get(row["case_key"])
        if case is None:
            raise AgreementError("vote unit has no candidates-surface case")
        uc = union.get(row["case_key"])
        if uc is None or row["action"] not in uc["actions"]:
            raise AgreementError("vote action is absent from its frozen union")
        votes = row.get("votes") or {}
        if set(votes) != set(REFERENCE_PANEL) or any(v not in LABELS for v in votes.values()):
            raise AgreementError("panel vote schema drifted")
        ids = uc["actions"][row["action"]]["ids"]
        if any(not isinstance(i, int) or i < 0 or i >= len(case["windows"]) for i in ids):
            raise AgreementError("union support id out of range for its case windows")
        n_yes = sum(v == "APPLIES" for v in votes.values())
        strata[n_yes] += 1
        anchors.append({
            "decision_key": f'{row["case_key"]}|{row["action"]}',
            "case_key": row["case_key"], "patient_id": str(case["patient_id"]),
            "param": row["param"], "action": row["action"], "stratum": n_yes,
            "reference_votes": dict(votes),
            "reference_majority": n_yes >= 2,
            "support_windows": list(ids),
            "selection_hash": LC._sha_bytes(
                f'{SELECTION_SEED}|{row["case_key"]}|{row["action"]}'.encode()),
        })
    if dict(strata) != EXPECTED_STRATA:
        raise AgreementError(f"panel vote strata drifted: {dict(strata)}")
    return anchors, by_case, dict(EXPECTED_STRATA)


def select_anchors() -> list[dict[str, Any]]:
    """Deterministic max-balance sampler with one globally unique patient."""
    anchors, _cases, _strata = _universe()
    grouped: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in anchors:
        grouped[row["stratum"]].append(row)
    selected: list[dict[str, Any]] = []
    used_patients: set[str] = set()
    parameter_counts: collections.Counter[str] = collections.Counter()
    action_counts: collections.Counter[str] = collections.Counter()
    for stratum in STRATA:
        for _ in range(PER_STRATUM):
            eligible = [row for row in grouped[stratum] if row["patient_id"] not in used_patients]
            if not eligible:
                raise AgreementError(f"cannot fill vote stratum {stratum} with distinct patients")
            chosen = min(eligible, key=lambda row: (
                parameter_counts[row["param"]], action_counts[row["action"]], row["selection_hash"]
            ))
            selected.append(chosen)
            used_patients.add(chosen["patient_id"])
            parameter_counts[chosen["param"]] += 1
            action_counts[chosen["action"]] += 1
    if len(selected) != EXACT_CASES or len(used_patients) != EXACT_CASES:
        raise AgreementError("60-case distinct-patient sampling failed")
    if set(parameter_counts) != {"LDL_C", "HbA1c", "eGFR", "ACR", "SBP", "DBP", "GLU"}:
        raise AgreementError("sample does not cover all seven parameters")
    if set(action_counts) != set(G3.ACTIONS):
        raise AgreementError("sample does not cover all eight actions")
    # Put one split-negative and one split-positive item first for the six-call prefix.
    first = min((x for x in selected if x["stratum"] == 1), key=lambda x: x["selection_hash"])
    second = min((x for x in selected if x["stratum"] == 2), key=lambda x: x["selection_hash"])
    rest = sorted((x for x in selected if x not in (first, second)),
                  key=lambda x: (x["stratum"], x["selection_hash"]))
    return [first, second, *rest]


def render_prompt(case: Mapping[str, Any], anchor: Mapping[str, Any]) -> str:
    """Render the original panel prompt, including uncapped union support, plus the local contract."""
    support = "\n".join(f'- ({case["windows"][i]["doc"]}) {case["windows"][i]["window"]}'
                        for i in anchor["support_windows"])
    if not support:
        raise AgreementError("empty support for a union action")
    base = G3.JUDGE_PROMPT.format(
        vignette=case["vignette"], action=anchor["action"],
        gloss=G3.GLOSS[anchor["action"]], support=support,
        param=case["param"], value=case["value"], unit=case["unit"])
    if MC._C3J_ANCHOR not in base:
        raise AgreementError("judge prompt drifted: verdict anchor not found")
    reference_matched = base[: base.index(MC._C3J_ANCHOR)] + MC._C3J_JSON_TAIL
    return reference_matched + (
        "\n\nLOCAL MACHINE-READABLE OUTPUT CONTRACT: Return one raw JSON object and no Markdown: "
        '{"verdict":"APPLIES|DOES_NOT_APPLY|NOT_ESTABLISHED","reason":"brief reason"}. '
        "The verdict must answer the clinical question above; keep the reason under 600 characters."
    )


def _settings(model: str) -> dict[str, int]:
    return dict(MODEL_SETTINGS[model])


# ---- freeze and validation ---------------------------------------------------
def freeze() -> dict[str, Any]:
    if all(path.is_file() for path in (SAMPLE, QUEUE, REFERENCE, MANIFEST)):
        return json.loads(MANIFEST.read_text())
    anchors = select_anchors()
    _all, cases, strata = _universe()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE, 0o700)
    sample_rows, reference, queue = [], {}, []
    for index, anchor in enumerate(anchors):
        case = cases[anchor["case_key"]]
        case_sha = LC._sha_bytes(LC._canonical(case))
        prompt = render_prompt(case, anchor)
        prompt_sha = LC._sha_bytes(prompt.encode())
        sample_rows.append({
            "sample_index": index, "decision_key": anchor["decision_key"],
            "patient_id": anchor["patient_id"], "case_key": anchor["case_key"],
            "case_sha256": case_sha, "param": anchor["param"], "action": anchor["action"],
            "stratum": anchor["stratum"], "selection_hash": anchor["selection_hash"],
            "prompt_sha256": prompt_sha,
        })
        reference[str(index)] = {
            "decision_key": anchor["decision_key"], "stratum": anchor["stratum"],
            "param": anchor["param"], "action": anchor["action"],
            "reference_votes": anchor["reference_votes"],
            "reference_majority": anchor["reference_majority"],
        }
        for model in JUDGES:
            settings = _settings(model)
            logical_id = LC._sha_bytes(
                f"{PROTOCOL}|{model}|{index}|{case_sha}|{prompt_sha}|"
                f"{LC.MODELS[model]['sha256']}|{LC._sha_bytes(LC._canonical(RESPONSE_SCHEMA))}".encode()
            )
            queue.append({
                "logical_id": logical_id, "sample_index": index, "model": model,
                "model_sha256": LC.MODELS[model]["sha256"], "case_sha256": case_sha,
                "prompt_sha256": prompt_sha,
                "schema_sha256": LC._sha_bytes(LC._canonical(RESPONSE_SCHEMA)),
                "param": anchor["param"], "action": anchor["action"],
                "stratum": anchor["stratum"], **settings,
            })
    LC._write_private(SAMPLE, {"schema": "mimic_c3_local_q4_sample", "cases": sample_rows})
    LC._write_private(REFERENCE, {"schema": "mimic_c3_reference_votes", "items": reference})
    LC._write_private(QUEUE, queue, lines=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "mimic_c3_local_q4_agreement_manifest_m3", "status": "FROZEN_LOCAL_ONLY",
        "protocol": PROTOCOL, "source_hashes": verify_sources(),
        "universe": {"cases": 420, "case_action_units": UNITS,
                     "reference_vote_strata": {str(k): v for k, v in strata.items()}},
        "sample": {"cases": EXACT_CASES, "distinct_patients": EXACT_CASES,
                   "anchors_per_vote_stratum": PER_STRATUM,
                   "private_sha256": LC._sha_file(SAMPLE)},
        "queue": {"logical_calls": EXACT_CALLS, "sha256": LC._sha_file(QUEUE),
                  "prefix_calls": 6, "remainder_calls": 174},
        "reference": {"private_sha256": LC._sha_file(REFERENCE),
                      "panel": list(REFERENCE_PANEL), "primary_rule": "at least 2 APPLIES",
                      "anchor": "the Bedrock C3 panel majority (pop_fair_gold_votes_m3)"},
        "prompt_surface": ("reference-matched: the exact Bedrock C3 judge prompt (candidates "
                           "vignette/windows + frozen union support ids + pinned structured-output "
                           "JSON tail) + the local serialization contract (labels unchanged)"),
        "models": {m: {"sha256": LC.MODELS[m]["sha256"],
                       "quantization": LC.MODELS[m]["quantization"],
                       "runtime": LC.MODELS[m]["runtime"], **_settings(m)} for m in JUDGES},
        "execution": {"loopback_only": True, "remote_calls": 0, "temperature": 0,
                      "seed": LC.SEED, "prefix_indexes": list(PREFIX_INDEXES),
                      "max_physical_attempts_per_logical_output": MAX_ATTEMPTS,
                      "fresh_attempt_identity": True, "model_fallback": False,
                      "semantic_repair": False},
        "estimand": {"primary": "local 2-of-3 APPLIES vs reference panel 2-of-3 APPLIES",
                     "agreement_gate": 0.80, "kappa_gate": 0.60,
                     "positive_and_negative_class_gate": 0.70,
                     "bootstrap_replicates": 10000},
        "governance": {"patient_artifacts": "private local volume only",
                       "repo_output": "aggregate and identifier-free only",
                       "mimic_gold_immutable": True, "automatic_full_expansion": False},
    }
    MANIFEST.write_bytes(LC.json_bytes(manifest))
    return manifest


def validate_frozen() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not all(path.is_file() for path in (SAMPLE, QUEUE, REFERENCE, MANIFEST)):
        raise AgreementError("the run is not frozen")
    manifest = json.loads(MANIFEST.read_text())
    queue = LC._read_jsonl(QUEUE)
    sample = json.loads(SAMPLE.read_text())["cases"]
    reference = json.loads(REFERENCE.read_text())["items"]
    if len(sample) != EXACT_CASES or len(reference) != EXACT_CASES or len(queue) != EXACT_CALLS:
        raise AgreementError("frozen sample/queue count drifted")
    if len({r["patient_id"] for r in sample}) != EXACT_CASES:
        raise AgreementError("frozen sample repeats a patient")
    if (collections.Counter(r["stratum"] for r in sample)
            != collections.Counter({0: 15, 1: 15, 2: 15, 3: 15})):
        raise AgreementError("frozen vote-stratum balance drifted")
    if (sample[0]["stratum"], sample[1]["stratum"]) != (1, 2):
        raise AgreementError("conformance prefix no longer covers both split strata")
    if len({r["logical_id"] for r in queue}) != EXACT_CALLS:
        raise AgreementError("logical request identity is not unique")
    if collections.Counter(r["model"] for r in queue) != collections.Counter({m: 60 for m in JUDGES}):
        raise AgreementError("per-model queue counts drifted")
    if (LC._sha_file(QUEUE) != manifest["queue"]["sha256"]
            or LC._sha_file(SAMPLE) != manifest["sample"]["private_sha256"]):
        raise AgreementError("frozen artifact hash drifted")
    verify_sources()
    return queue, manifest


def _paths(model: str) -> tuple[Path, Path, Path, Path]:
    return tuple(PRIVATE / f"{model}_{suffix}" for suffix in (
        "cache.local.json", "attempts.local.jsonl", "invalid.local.json", "state.local.json"
    ))  # type: ignore[return-value]


def preflight() -> dict[str, Any]:
    validate_frozen()
    observed = {}
    for model in JUDGES:
        spec = LC.MODELS[model]
        path = Path(spec["path"])
        if not path.is_file() or path.stat().st_size != spec["bytes"]:
            raise AgreementError(f"pinned model asset is missing or has wrong size: {model}")
        if LC._verified_asset_hash(path, spec["sha256"]) != spec["sha256"]:
            raise AgreementError(f"pinned model hash drifted: {model}")
        runtime_dir, binary, commit = LC._runtime_for(model)
        if not binary.is_file():
            raise AgreementError(f"pinned local runtime is missing: {model}")
        actual_commit = subprocess.run(
            ["git", "-C", str(runtime_dir), "rev-parse", "HEAD"], check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        if actual_commit != commit:
            raise AgreementError(f"local runtime commit drifted: {model}")
        observed[model] = {"model_sha256": spec["sha256"], "runtime_commit": actual_commit,
                           "server_sha256": LC._sha_file(binary)}
    return {"status": "PASS", "loopback": LC.BASE_URL, "models": observed}


def _start_server(model: str, timeout: int = 900) -> None:
    settings = _settings(model)
    LC.start_server(model, timeout, context=settings["context"],
                    max_tokens=settings["max_tokens"],
                    reasoning_budget=settings["reasoning_budget"],
                    g9_compatibility=(model == "g9"))


# ---- the run loop ------------------------------------------------------------
def _validate_response(parsed: Mapping[str, Any]) -> dict[str, str]:
    """Accept either JSON shape supplied in the prompt.

    Map the panel's reasoning field to the local reason field and accept its
    1,500-character limit. The analysis uses only the verdict.
    """
    if set(parsed) == {"verdict", "reasoning"}:
        parsed = {"verdict": parsed["verdict"], "reason": parsed["reasoning"]}
    if set(parsed) != {"verdict", "reason"} or parsed.get("verdict") not in LABELS:
        raise AgreementError("local judge response schema/label mismatch")
    reason = parsed.get("reason")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1500:
        raise AgreementError("local judge reason is empty or exceeds 1500 characters")
    return {"verdict": str(parsed["verdict"]), "reason": reason.strip()}


def _cases_by_index() -> dict[int, tuple[dict[str, Any], dict[str, Any]]]:
    anchors, by_case, _strata = _universe()
    anchors_by_key = {row["decision_key"]: row for row in anchors}
    sample = json.loads(SAMPLE.read_text())["cases"]
    out = {}
    for row in sample:
        anchor = anchors_by_key.get(row["decision_key"])
        if anchor is None or anchor["case_key"] != row["case_key"]:
            raise AgreementError("frozen sample no longer resolves to its source anchor")
        out[int(row["sample_index"])] = (by_case[row["case_key"]], anchor)
    return out


def _run_model(model: str, rows: Sequence[dict[str, Any]], timeout: int) -> None:
    cache_path, ledger_path, invalid_path, state_path = _paths(model)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    cases = _cases_by_index()
    server_ready = False
    for row in rows:
        logical_id = row["logical_id"]
        if logical_id in cache:
            continue
        while logical_id not in cache:
            events = LC._read_jsonl(ledger_path) if ledger_path.exists() else []
            ordinal = LC._attempts(events, logical_id)
            if ordinal >= MAX_ATTEMPTS:
                LC._write_private(state_path, {"status": "FAILED_MAX_ATTEMPTS", "valid": len(cache),
                                               "logical_id_sha256": LC._sha_bytes(logical_id.encode())})
                raise AgreementError(
                    f"{model} exhausted {MAX_ATTEMPTS} physical attempts for one output")
            attempt_id = LC.attempt_identity(logical_id, ordinal)
            if not server_ready:
                _start_server(model)
                server_ready = True
            case, anchor = cases[int(row["sample_index"])]
            prompt = render_prompt(case, anchor)
            if (LC._sha_bytes(LC._canonical(case)) != row["case_sha256"] or
                    LC._sha_bytes(prompt.encode()) != row["prompt_sha256"]):
                raise AgreementError("just-in-time case/prompt drifted")
            token_count = LC._token_count(prompt)
            if token_count + row["max_tokens"] + 256 > row["context"]:
                raise AgreementError(f"{model} prompt would exceed its frozen context")
            LC._append(ledger_path, {"event": "attempt_started", "attempt_id": attempt_id,
                                     "logical_id": logical_id, "sample_index": row["sample_index"],
                                     "time": time.time()})
            response = None
            try:
                response = LC._call(model, prompt, timeout, max_tokens=row["max_tokens"],
                                    reasoning_budget=row["reasoning_budget"],
                                    response_schema=RESPONSE_SCHEMA)
                raw, detail = LC._response_content(response, model)
                parsed = _validate_response(detail["parsed"])
            except Exception as exc:
                invalid = json.loads(invalid_path.read_text()) if invalid_path.exists() else {}
                invalid[attempt_id] = {"sample_index": row["sample_index"], "model": model,
                                       "error_type": type(exc).__name__, "error": str(exc),
                                       "raw_response": response}
                LC._write_private(invalid_path, invalid)
                LC._append(ledger_path, {"event": "attempt_failed", "attempt_id": attempt_id,
                                         "logical_id": logical_id,
                                         "error_type": type(exc).__name__, "time": time.time()})
                try:
                    LC.stop_server()
                except Exception:
                    pass
                server_ready = False
                time.sleep(min(120, 15 * (2 ** ordinal)))
                continue
            cache[logical_id] = {
                "logical_id": logical_id, "attempt_id": attempt_id,
                "sample_index": row["sample_index"], "model": model,
                "model_sha256": row["model_sha256"], "case_sha256": row["case_sha256"],
                "prompt_sha256": row["prompt_sha256"], "prompt_tokens": token_count,
                "parsed": parsed, "raw_text": raw,
                **{k: v for k, v in detail.items() if k != "parsed"},
            }
            LC._write_private(cache_path, cache)
            LC._append(ledger_path, {"event": "attempt_completed_valid", "attempt_id": attempt_id,
                                     "logical_id": logical_id, "time": time.time()})
            LC._write_private(state_path, {"status": "RUNNING", "valid": len(cache), "exact": 60})
            _write_status(model, int(row["sample_index"]))
            print(f"MIMIC C3 local judge {model}: {len(cache)}/60 valid", flush=True)
    if server_ready:
        LC.stop_server()
    LC._write_private(state_path, {"status": "COMPLETE" if len(cache) == 60 else "PREFIX_COMPLETE",
                                   "valid": len(cache), "exact": 60,
                                   "cache_sha256": LC._sha_file(cache_path)})


def _cache_values(model: str) -> dict[str, Any]:
    path = _paths(model)[0]
    return json.loads(path.read_text()) if path.exists() else {}


def _prefix_complete() -> bool:
    queue = LC._read_jsonl(QUEUE)
    expected = {row["logical_id"] for row in queue if row["sample_index"] in PREFIX_INDEXES}
    observed = set().union(*(set(_cache_values(model)) for model in JUDGES))
    return len(expected) == 6 and expected <= observed


def _write_status(current_model: str | None = None, current_index: int | None = None) -> None:
    stages = {}
    for model in JUDGES:
        cache = _cache_values(model)
        events = LC._read_jsonl(_paths(model)[1]) if _paths(model)[1].exists() else []
        stages[model] = {
            "valid": len(cache), "exact": 60,
            "attempts": sum(e.get("event") == "attempt_started" for e in events),
            "failed_attempts": sum(e.get("event") == "attempt_failed" for e in events),
        }
    LC._write_private(STATUS, {"schema": "mimic_c3_local_q4_execution_status",
                               "updated_unix": time.time(), "current_model": current_model,
                               "current_index": current_index,
                               "prefix_complete": _prefix_complete() if QUEUE.exists() else False,
                               "stages": stages, "result_ready": RESULT.exists(),
                               "remote_calls": 0})


# ---- readout -----------------------------------------------------------------
def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def _bootstrap(rows: Sequence[Mapping[str, Any]], replicates: int = 10000) -> dict[str, Any]:
    grouped: dict[int, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for row in rows:
        grouped[int(row["stratum"])].append(row)
    rng = random.Random(BOOTSTRAP_SEED)
    collected: dict[str, list[float]] = collections.defaultdict(list)
    for _ in range(replicates):
        draw = [rng.choice(grouped[s]) for s in STRATA for _ in range(len(grouped[s]))]
        score = binary_agreement([bool(x["reference"]) for x in draw],
                                 [bool(x["candidate"]) for x in draw])
        for key in ("agreement", "cohen_kappa", "gwet_ac1"):
            if score[key] is not None:
                collected[key].append(float(score[key]))
    return {"replicates": replicates, "seed": BOOTSTRAP_SEED,
            "resampling": "within each reference APPLIES-vote stratum",
            "intervals_95": {k: [_percentile(v, .025), _percentile(v, .975)]
                             for k, v in collected.items()}}


def _weighted_projection(rows: Sequence[Mapping[str, Any]],
                         populations: Mapping[int, int]) -> dict[str, Any]:
    total = sum(populations.values())
    cells: collections.Counter[tuple[bool, bool]] = collections.Counter()
    for stratum, population in populations.items():
        group = [row for row in rows if int(row["stratum"]) == stratum]
        for row in group:
            cells[(bool(row["reference"]), bool(row["candidate"]))] += population / total / len(group)
    tn, fp = cells[(False, False)], cells[(False, True)]
    fn, tp = cells[(True, False)], cells[(True, True)]
    po = tn + tp
    p_ref, p_new = tp + fn, tp + fp
    pe = p_ref * p_new + (1 - p_ref) * (1 - p_new)
    pbar = (p_ref + p_new) / 2
    pe_ac1 = 2 * pbar * (1 - pbar)
    safe = lambda a, b: None if b == 0 else a / b
    return {"target_universe_n": total,
            "stratum_counts": {str(k): v for k, v in populations.items()},
            "agreement": po, "cohen_kappa": safe(po - pe, 1 - pe),
            "gwet_ac1": safe(po - pe_ac1, 1 - pe_ac1),
            "confusion_proportions": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def analyze() -> dict[str, Any]:
    queue, manifest = validate_frozen()
    reference = json.loads(REFERENCE.read_text())["items"]
    by_model = {m: _cache_values(m) for m in JUDGES}
    if any(len(cache) != 60 for cache in by_model.values()):
        raise AgreementError("analysis requires 60 validated outputs from every local judge")
    row_by_model_index = {(row["model"], int(row["sample_index"])): row for row in queue}
    items, judge_votes = [], {m: [] for m in (*REFERENCE_PANEL, *JUDGES)}
    categorical = []
    for index in range(60):
        ref = reference[str(index)]
        local_labels = {}
        for model in JUDGES:
            logical = row_by_model_index[(model, index)]["logical_id"]
            local_labels[model] = by_model[model][logical]["parsed"]["verdict"]
        local_yes = sum(v == "APPLIES" for v in local_labels.values())
        row = {"stratum": ref["stratum"], "param": ref["param"], "action": ref["action"],
               "reference": bool(ref["reference_majority"]), "candidate": local_yes >= 2}
        items.append(row)
        for model in REFERENCE_PANEL:
            judge_votes[model].append(ref["reference_votes"][model] == "APPLIES")
        for model in JUDGES:
            judge_votes[model].append(local_labels[model] == "APPLIES")
        ref_major = collections.Counter(ref["reference_votes"].values()).most_common()
        loc_major = collections.Counter(local_labels.values()).most_common()
        categorical.append(
            {"reference": ref_major[0][0] if len(ref_major) == 1 or ref_major[0][1] > ref_major[1][1] else None,
             "local": loc_major[0][0] if len(loc_major) == 1 or loc_major[0][1] > loc_major[1][1] else None})
    primary = binary_agreement([x["reference"] for x in items], [x["candidate"] for x in items])
    confusion = primary["confusion_reference_rows"]
    tn, fp = confusion["reject"]["candidate_reject"], confusion["reject"]["candidate_retain"]
    fn, tp = confusion["retain"]["candidate_reject"], confusion["retain"]["candidate_retain"]
    primary["reference_positive_agreement"] = tp / (tp + fn)
    primary["reference_negative_agreement"] = tn / (tn + fp)
    primary["bootstrap"] = _bootstrap(items)
    gate = {"all_outputs_valid": True, "agreement_at_least_0_80": primary["agreement"] >= .80,
            "kappa_at_least_0_60": primary["cohen_kappa"] is not None and primary["cohen_kappa"] >= .60,
            "positive_agreement_at_least_0_70": primary["reference_positive_agreement"] >= .70,
            "negative_agreement_at_least_0_70": primary["reference_negative_agreement"] >= .70}
    gate["pass"] = all(gate.values())
    all_judges = (*REFERENCE_PANEL, *JUDGES)
    pairwise = {a: {b: binary_agreement(judge_votes[a], judge_votes[b])
                    for b in all_judges} for a in all_judges}
    per_local = {m: binary_agreement([x["reference"] for x in items], judge_votes[m])
                 for m in JUDGES}
    by_stratum = {str(s): binary_agreement(
        [x["reference"] for x in items if x["stratum"] == s],
        [x["candidate"] for x in items if x["stratum"] == s]) for s in STRATA}
    three_class_usable = [x for x in categorical
                          if x["reference"] is not None and x["local"] is not None]
    report = {
        "schema": "mimic_c3_local_q4_agreement_results_m3", "sample_cases": 60,
        "logical_outputs": 180, "primary_local_majority_vs_reference_majority": primary,
        "gate": gate,
        "decision": "SUPPORTS_LOCAL_JUDGE_PANEL" if gate["pass"] else "LOCAL_PANEL_NOT_VALIDATED",
        "reference_panel": list(REFERENCE_PANEL),
        "per_local_judge_vs_reference_majority": per_local,
        "six_judge_pairwise_binary_agreement": pairwise,
        "local_panel_fleiss_kappa": fleiss_kappa_binary(
            [[judge_votes[m][i] for m in JUDGES] for i in range(60)]),
        "three_class_panel_majority": {
            "usable": len(three_class_usable),
            "excluded_all_different_or_tied": 60 - len(three_class_usable),
            "exact_agreement": (sum(x["reference"] == x["local"] for x in three_class_usable) /
                                len(three_class_usable) if three_class_usable else None)},
        "by_reference_vote_stratum": by_stratum,
        "prevalence_weighted_projection": _weighted_projection(items, EXPECTED_STRATA),
        "sample_composition": {"parameters": dict(collections.Counter(x["param"] for x in items)),
                               "actions": dict(collections.Counter(x["action"] for x in items)),
                               "vote_strata": dict(collections.Counter(str(x["stratum"]) for x in items))},
        "interpretation": (
            "Local-only, balanced 60-anchor MIMIC C3 judge-agreement readout against the Bedrock "
            "panel majority (sonnet5/terra/grok46) on the panel's own prompts. Symmetric "
            "agreement: the Bedrock panel is the study's frozen reference, not clinical ground "
            "truth. A pass supports Gemma/Muse/G9 as a fully local deployment panel; it does not "
            "replace MIMIC gold, establish clinical correctness, prove cohort transportability, "
            "or authorize full expansion."),
        "remote_calls": 0, "automatic_full_expansion": False,
        "queue_sha256": manifest["queue"]["sha256"],
    }
    RESULT.write_bytes(LC.json_bytes(report))
    _write_status()
    return report


def run(timeout: int = 3600) -> dict[str, Any]:
    queue, _manifest = validate_frozen()
    LC.sanitize_environment()
    preflight()
    lock = RUN_LOCK.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise AgreementError("another local agreement runner is active") from exc
    try:
        # Structural conformance: two split cases across all three model families.
        for model in JUDGES:
            rows = [r for r in queue if r["model"] == model and r["sample_index"] in PREFIX_INDEXES]
            _run_model(model, rows, timeout)
        if not _prefix_complete():
            raise AgreementError("six-output conformance prefix did not complete")
        for model in JUDGES:
            rows = [r for r in queue
                    if r["model"] == model and r["sample_index"] not in PREFIX_INDEXES]
            _run_model(model, rows, timeout)
        result = analyze()
        return {"status": "COMPLETE", "decision": result["decision"]}
    finally:
        try:
            LC.stop_server()
        except Exception:
            pass
        _write_status()


def status() -> dict[str, Any]:
    if not MANIFEST.exists():
        return {"status": "NOT_FROZEN"}
    _write_status()
    return json.loads(STATUS.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command",
                        choices=("freeze", "validate", "preflight", "run", "status", "analyze"))
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.command == "freeze":
        value = freeze()
    elif args.command == "validate":
        queue, manifest = validate_frozen()
        value = {"status": "PASS", "calls": len(queue),
                 "queue_sha256": manifest["queue"]["sha256"]}
    elif args.command == "preflight":
        value = preflight()
    elif args.command == "run":
        value = run(args.timeout)
    elif args.command == "status":
        value = status()
    else:
        value = analyze()
    print(json.dumps(value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
