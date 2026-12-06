"""Use a language model to extract atomic recommendations from guideline text.

This is the primary extractor for fallback_generic, kdigo, endocrine_society,
aace_us, ace_singapore, ase, and aha_acc_ecdp. It reads the cleaned document
in token-bounded windows from qa.llm_review.token_windows. Each result includes
the recommendation as printed, its number, grade, kind, and supporting
rationale, with a window index for tracing.

The function returns the cleaned source and the raw recommendations.
assemble.py checks grounding, removes cross-window duplicates, normalizes
grades, and builds nodes.

Usage (library module):
    cleaned, recs = extract_source(Path("combined_guidelines/<document>.md"),
                                   llm, encoder)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipelines.qa.llm_review import token_windows
from pipelines.validator.clean import clean_text
# thin client wrapper around the vendor SDK; reads its key from the environment
from pipelines.validator.llm_client import invoke_json

_SYSTEM_PROMPT = """You extract clinical recommendations from an excerpt of a \
clinical practice guideline. Return EVERY atomic, actionable clinical \
recommendation or practice point in the excerpt.

For each one, produce an object with:
- "statement": the recommendation directive itself, copied VERBATIM from the \
excerpt. Include only the actionable sentence(s) -- NOT the surrounding \
rationale, evidence discussion, or background. Copy the exact wording so it can \
be located in the source text.
- "rec_number": the recommendation's number/label exactly as printed \
(e.g. "1.2.3", "R2.1", "3"), or null if it is unnumbered.
- "section": the nearest section / topic heading this recommendation falls \
under, copied from the excerpt (e.g. "Insulin Therapy", "Metformin", \
"SGLT-2 Inhibitors"), or null. Many documents restart numbering at 1 in each \
section, so this is needed to tell same-numbered recommendations apart.
- "grade_raw": the grade / class / level / strength-of-evidence tag exactly as \
printed for THIS recommendation (e.g. "Grade 1B", "(1|OOOO-symbol)", \
"Class IIa; Level B", "Strong recommendation, high certainty of evidence"), or \
null if the excerpt shows none for it. Some documents (e.g. the ADA Standards \
of Care) print the evidence rating as a SINGLE trailing letter -- A, B, C, or E \
-- at the very end of the recommendation; capture that letter as grade_raw and \
do NOT include it in the statement.
- "node_kind": "practice_point" for KDIGO "Practice Point" items and other \
ungraded practical-guidance statements; otherwise "recommendation".
- "supporting_text": the rationale / evidence paragraph(s) in the excerpt that \
belong to THIS recommendation, copied verbatim, or "" if none appear here.

Rules:
- Extract only genuine clinical directives (telling a clinician what to do, \
consider, avoid, or a graded clinical statement). Do NOT extract headings, \
table-of-contents entries, author/affiliation lists, background prose, figure \
or table captions, or reference lists.
- The "statement" must be a complete directive SENTENCE. Do NOT return a bare \
table/list cell or noun phrase (e.g. "Exercise and acupuncture", "12-lead ECG", \
"Serum creatinine") on its own, and do NOT paste a Markdown table or figure \
caption into the statement -- if a table lists options/tests, either skip it or \
phrase the actionable directive it supports as a full sentence.
- Copy "statement" and "grade_raw" VERBATIM. Never paraphrase, translate, \
summarize, or invent text. If a field is absent use null (or "" for \
supporting_text).
- If a single numbered item bundles several distinct directives, still return \
one object per item using its number; do not split a numbered item.
- If the excerpt contains no recommendations, return an empty list.

Respond with a JSON object of exactly this shape:
{"recommendations": [{"statement": "...", "rec_number": "... or null", \
"section": "... or null", "grade_raw": "... or null", \
"node_kind": "recommendation", "supporting_text": "..."}]}"""


def extract_window(llm, window_text: str) -> list[dict]:
    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=f"EXCERPT:\n{window_text}"),
    ]
    parsed = invoke_json(llm, messages)
    if not isinstance(parsed, dict):
        return []
    recs = parsed.get("recommendations", [])
    return recs if isinstance(recs, list) else []


def extract_source(source_path: Path, llm, encoder, max_workers: int = 8) -> tuple[str, list[dict]]:
    """Return (cleaned_source_text, flat list of raw rec dicts across windows).

    Each rec dict is tagged with its originating "window_index" for tracing.
    """
    raw_text = source_path.read_text(encoding="utf-8")
    cleaned = clean_text(raw_text)
    windows = token_windows(cleaned, encoder)

    def run(idx_window: tuple[int, str]) -> tuple[int, list[dict]]:
        idx, window_text = idx_window
        return idx, extract_window(llm, window_text)

    results: list[list[dict] | None] = [None] * len(windows)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for idx, recs in pool.map(run, enumerate(windows)):
            results[idx] = recs

    flat: list[dict] = []
    for idx, recs in enumerate(results or []):
        for rec in (recs or []):
            if isinstance(rec, dict):
                rec = dict(rec)
                rec["window_index"] = idx
                flat.append(rec)
    return cleaned, flat
