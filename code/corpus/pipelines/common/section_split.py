"""Generic heading-based section splitter, shared by org scripts whose
source documents don't carry atomic per-item recommendation numbering.

Splits a document at every markdown heading (any level #-######) into
contiguous parent sections; the shared child chunker further subdivides
any oversized section. Each section is classified by its heading text into
one of a small set of node kinds so callers can preserve "recommendation"/
"general_principle" as first-class kinds without per-item numbering.
"""
from __future__ import annotations

import re

_HEADING_RE = re.compile(r'(?m)^#{1,6}\s+\S')

_RECOMMENDATION_HEADING_RE = re.compile(r'\bRecommendations?\b', re.IGNORECASE)
_GENERAL_PRINCIPLE_HEADING_RE = re.compile(r'\bGeneral\s+Principles?\b', re.IGNORECASE)
_APPENDIX_HEADING_RE = re.compile(
    r'\bReferences?\b|\bAppendix\b|\bAcknowledge?ments?\b|\bDisclosures?\b'
    r'|\bConflicts?\s+of\s+Interest\b',
    re.IGNORECASE,
)


def classify_heading(heading_text: str) -> str:
    if _RECOMMENDATION_HEADING_RE.search(heading_text):
        return 'recommendation'
    if _GENERAL_PRINCIPLE_HEADING_RE.search(heading_text):
        return 'general_principle'
    if _APPENDIX_HEADING_RE.search(heading_text):
        return 'appendix'
    return 'section'


def split_by_heading(text: str) -> list[dict]:
    """Return a list of {start, end, title, node_kind} boundaries in
    document order. Text before the first heading (if any) becomes a
    'front_matter' section. Schema-agnostic -- callers build actual node
    dicts from these boundaries."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        stripped = text.strip()
        if not stripped:
            return []
        return [{'start': 0, 'end': len(text), 'title': 'Front Matter', 'node_kind': 'front_matter'}]

    sections = []
    if matches[0].start() > 0 and text[:matches[0].start()].strip():
        sections.append({'start': 0, 'end': matches[0].start(), 'title': 'Front Matter', 'node_kind': 'front_matter'})

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        line_end = text.find('\n', start)
        heading_line = text[start:line_end] if line_end != -1 else text[start:]
        title = re.sub(r'^#{1,6}\s+', '', heading_line).strip()
        sections.append({'start': start, 'end': end, 'title': title, 'node_kind': classify_heading(title)})

    return sections
