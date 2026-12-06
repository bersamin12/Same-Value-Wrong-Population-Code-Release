"""Review regex-extracted nodes from aha_acc_table and esc against the source.

The model proposes missed recommendations and grade fixes for each source
window. Accepted additions use the same grounding and normalization as the
primary extractor and carry validation_source="llm_added". Accepted grade
fixes patch copies of existing nodes and carry validation_source="llm_grade_fixed".
A proposed fix is skipped if its reason says the grade already matches.

The function returns the validated node copies and reconciliation counts.

Usage (library module):
    nodes, stats = reconcile_file(Path("combined_guidelines/<document>.md"),
                                  nodes, llm, encoder, template=template,
                                  organization=organization)
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipelines.common.tokens import count_tokens
from pipelines.qa.llm_review import nodes_in_window, token_windows
from pipelines.validator.assemble import build_nodes, is_source_contained
from pipelines.validator.clean import clean_text, clean_text_preserve_tables
# thin client wrapper around the vendor SDK; reads its key from the environment
from pipelines.validator.llm_client import invoke_json
from pipelines.validator.normalize import normalize_grade

_WS_RE = re.compile(r'\s+')
# Reasons that actually conclude "no problem": drop these. This class of false
# positive turns up in grade_mismatches.
_NO_MISMATCH_RE = re.compile(
    r'no\s+mismatch|matches?\b|is\s+correct|correctly\s+(?:extracted|graded|matched)|consistent\s+with',
    re.IGNORECASE,
)

_SYSTEM_PROMPT = """You are reconciling a regex extraction pipeline against the \
source of a clinical practice guideline. You are given a raw excerpt and the \
recommendation nodes already extracted from it. Return ONLY corrections -- never \
re-emit nodes that are already correct.

1. "missed_recommendations": atomic clinical recommendations or practice points \
present in the excerpt but NOT represented in the extracted node list. For each, \
use the same fields as extraction: "statement" (VERBATIM from the excerpt), \
"rec_number" (as printed, or null), "section" (nearest topic heading, or null), \
"grade_raw" (the verbatim grade/class/level tag, or null), "node_kind" \
("recommendation" or "practice_point"), "supporting_text" (verbatim, or "").
2. "grade_corrections": for an already-extracted node whose grade is WRONG per \
the excerpt, return {"node_id": "<id from the list>", "corrected_grade_raw": \
"<the verbatim grade/class/level token the excerpt actually states>", "reason": \
"..."}. Only include a node if the excerpt CONTRADICTS its current grade. Do NOT \
include a node whose grade already matches, and do NOT include an entry whose \
reason concludes there is no mismatch.

Be conservative. Copy all text verbatim; never paraphrase or invent. If there \
are no issues of a given type, use an empty list.

Respond with a JSON object of exactly this shape:
{"missed_recommendations": [{"statement": "...", "rec_number": null, \
"section": null, "grade_raw": null, "node_kind": "recommendation", \
"supporting_text": ""}], "grade_corrections": [{"node_id": "...", \
"corrected_grade_raw": "...", "reason": "..."}]}"""


def _norm(s) -> str:
    return _WS_RE.sub(' ', ('' if s is None else str(s))).strip().lower()


def _node_summary(n: dict) -> dict:
    m = n["metadata"]
    return {
        "node_id": n["node_id"],
        "rec_number": m.get("rec_number"),
        "class_of_recommendation": m.get("class_of_recommendation"),
        "evidence_grade": m.get("evidence_grade"),
        "grade_raw": m.get("grade_raw"),
        "snippet": n["text"][:150],
    }


def _reconcile_window(llm, window_text: str, matched_nodes: list[dict]) -> dict:
    import json

    from langchain_core.messages import HumanMessage, SystemMessage

    summaries = [_node_summary(n) for n in matched_nodes]
    user = (
        f"EXCERPT:\n{window_text}\n\n"
        f"ALREADY-EXTRACTED NODES IN THIS EXCERPT:\n{json.dumps(summaries, ensure_ascii=False, indent=2)}"
    )
    messages = [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=user)]
    parsed = invoke_json(llm, messages)
    if not isinstance(parsed, dict):
        return {"missed_recommendations": [], "grade_corrections": []}
    return {
        "missed_recommendations": parsed.get("missed_recommendations") or [],
        "grade_corrections": parsed.get("grade_corrections") or [],
    }


def reconcile_file(
    source_path: Path,
    nodes: list[dict],
    llm,
    encoder,
    *,
    template: str,
    organization: str,
    max_workers: int = 8,
) -> tuple[list[dict], dict]:
    """Return copies of the validated nodes and the reconciliation counts.

    Apply grade fixes to the copies and append accepted missed recommendations.
    """
    raw = source_path.read_text(encoding="utf-8")
    cleaned_windows_src = clean_text_preserve_tables(raw)
    cleaned_plain = clean_text(raw)
    parents = [n for n in nodes if n["node_type"] == "parent"]
    windows = token_windows(cleaned_windows_src, encoder)

    def run(idx_window: tuple[int, str]):
        idx, wtext = idx_window
        return idx, _reconcile_window(llm, wtext, nodes_in_window(wtext, parents))

    results: list[dict | None] = [None] * len(windows)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, res in pool.map(run, enumerate(windows)):
            results[idx] = res

    missed: list[dict] = []
    corrections: dict[str, dict] = {}  # node_id -> correction (first valid wins)
    for res in results:
        if not res:
            continue
        missed.extend(m for m in (res.get("missed_recommendations") or []) if isinstance(m, dict))
        for c in res.get("grade_corrections") or []:
            if not isinstance(c, dict):
                continue
            nid = str(c.get("node_id") or "").strip()
            if not nid or nid in corrections:
                continue
            if _NO_MISMATCH_RE.search(str(c.get("reason") or "")):
                continue  # false positive: reason concludes there is no mismatch
            corrections[nid] = c

    # Clean the copied regex nodes with the same rules as primary extraction.
    # Keep table rows intact because AHA and ESC recommendation nodes use them.
    node_by_id = {n["node_id"]: n for n in parents}
    applied = 0
    out_nodes = []
    for n in nodes:
        copy = dict(n, metadata=dict(n["metadata"]))
        cleaned = clean_text_preserve_tables(copy["text"])
        if cleaned != copy["text"]:
            copy["text"] = cleaned
            copy["metadata"]["char_count"] = len(cleaned)
            copy["metadata"]["token_count"] = count_tokens(cleaned, encoder)
        out_nodes.append(copy)
    out_by_id = {n["node_id"]: n for n in out_nodes}
    for nid, c in corrections.items():
        target = node_by_id.get(nid)
        # Apply grade fixes only to recommendations. DeepSeek sometimes assigns
        # a nearby grade to a context node, which must keep its grade fields null.
        if not target or target["metadata"].get("node_kind") != "recommendation":
            continue
        cor, evidence, grade_raw, grading_system = normalize_grade(
            template, c.get("corrected_grade_raw"), organization=organization
        )
        if not (cor or evidence):
            continue  # correction didn't yield a parseable grade -- skip
        current = (target["metadata"].get("class_of_recommendation"), target["metadata"].get("evidence_grade"))
        if (cor, evidence) == current:
            continue  # already matches -- nothing to fix
        # patch the parent and its children (children carry a grade copy); never a practice_point,
        # even one whose parent_id happens to point at this recommendation.
        for n in out_nodes:
            if n["metadata"].get("node_kind") != "recommendation":
                continue
            if n["node_id"] == nid or n["metadata"].get("parent_id") == nid:
                n["metadata"]["class_of_recommendation"] = cor
                n["metadata"]["evidence_grade"] = evidence
                n["metadata"]["grade_raw"] = grade_raw
                n["metadata"]["grading_system"] = grading_system
                n["metadata"]["validation_source"] = "llm_grade_fixed"
        applied += 1

    # QA_GRADE_ONLY skips additions. When the prompt omits practice points,
    # DeepSeek can mistake their supporting rationale for missed recommendations.
    grade_only = os.environ.get("QA_GRADE_ONLY", "").strip().lower() in ("1", "true", "yes")
    graded_ids: set = set()
    added_graded: list[dict] = []
    added_ungraded_dropped = 0
    add_stats = {"parents": 0, "dropped_uncontained": 0}
    if not grade_only:
        # --- Suppress "missed" recs that are actually already extracted -------
        existing_norm = [_norm(n["text"]) for n in parents]
        existing_joined = " ⁣ ".join(existing_norm)

        def already_present(stmt: str) -> bool:
            ns = _norm(stmt)
            return bool(ns) and (ns[:80] in existing_joined)

        fresh = [r for r in missed if r.get("statement") and not already_present(r["statement"])]

        added_nodes, add_stats = build_nodes(
            fresh, cleaned_plain,
            source_document=source_path.name,
            organization=organization,
            template=template,
            encoder=encoder,
            validation_source="llm_added",
        )
        # Require a grade for additions in esc and aha_acc_table. The parser already
        # captures the graded rows, and ungraded candidates usually repeat them in prose.
        graded_ids = {
            n["node_id"] for n in added_nodes
            if n["node_type"] == "parent"
            and (n["metadata"].get("class_of_recommendation") or n["metadata"].get("evidence_grade"))
        }
        added_graded = [
            n for n in added_nodes
            if (n["node_type"] == "parent" and n["node_id"] in graded_ids)
            or (n["node_type"] == "child" and n["metadata"].get("parent_id") in graded_ids)
        ]
        added_ungraded_dropped = add_stats["parents"] - len(graded_ids)
    out_nodes.extend(added_graded)

    stats = {
        "baseline_parents": len(parents),
        "baseline_graded": sum(
            1 for n in parents
            if n["metadata"].get("class_of_recommendation") or n["metadata"].get("evidence_grade")
        ),
        "grade_corrections_applied": applied,
        "missed_candidates": len(missed),
        "recs_added": len(graded_ids),
        "added_ungraded_dropped": added_ungraded_dropped,
        "added_dropped_uncontained": add_stats["dropped_uncontained"],
    }
    return out_nodes, stats
