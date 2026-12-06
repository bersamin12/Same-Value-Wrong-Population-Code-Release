"""Parse legacy AHA/ACC recommendation tables with five NHLBI columns.

Emit one recommendation parent per row using the shared pre-modular helpers.

Usage:
    python -m pipelines.aha_nhlbi [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re

from pipelines.common import aha_premodular_common as C

ORGANIZATION = "AHA/ACC"
TEMPLATE = "aha_nhlbi"
EVIDENCE_QUALITY_SYSTEM = "NHLBI_EVIDENCE_QUALITY"

# Section 3 holds the CQ evidence reviews: "## 3. CQs and Corresponding ESs" up to
# the next h2 (## 4. Gaps in Evidence ...).
_SEC3_RE = re.compile(r'(?m)^##\s+3\.\s+CQs?\b.*$')
_NEXT_H2_RE = re.compile(r'(?m)^##\s+\d')
# An Evidence Statement starts a line: "ES1.", "ES4a.", "ES6 (continued).",
# "ES2a (Short-Term Weight Loss).". The optional parenthetical is either "(continued)"
# or a descriptive label.
_ES_START_RE = re.compile(r'(?m)^ES(\d+[a-z]?)(\s*\([^)]*\))?\.\s')
# Its quality grade -- rendered variously (h5 heading, bullet, or bare line):
#   "##### • Strength of Evidence: High", "• Strength of the Evidence: Low".
_STRENGTH_RE = re.compile(r'Strength of (?:the )?Evidence:\s*(High|Moderate|Low)', re.IGNORECASE)
# Topic / CQ sub-headings inside section 3 (h3-h6). Strength-of-evidence h5 lines are
# NOT topic headings and are filtered out.
_ES_HEADING_RE = re.compile(r'(?m)^#{3,6}\s+(.+?)\s*$')
_SUBSEC_NUM_RE = re.compile(r'^(\d+(?:\.\d+)*)')
_ES_DISPLAY_MATH_RE = re.compile(r'^\$\$')


def _clean_es_block(block: str) -> str:
    """Verbatim ES statement text: drop the strength-of-evidence grade lines, page
    markers, and standalone display-math spans; strip stray heading hashes. Bullets and
    their sub-statement text are kept (they are part of the evidence statement)."""
    out = []
    for line in block.splitlines():
        s = line.strip()
        if not s:
            continue
        if C._PAGE_COMMENT_RE.match(s) or _STRENGTH_RE.search(s):
            continue
        if _ES_DISPLAY_MATH_RE.match(s):
            continue
        s = re.sub(r'^#{1,6}\s*', '', s)          # strip any leading heading hashes
        if s:
            out.append(s)
    return "\n".join(out).strip()


def evidence_statements(text: str, filename: str) -> list[dict]:
    """Emit one graded practice_point per Evidence Statement in section 3."""
    m = _SEC3_RE.search(text)
    if not m:
        return []
    sec_start, sec_end = m.end(), len(text)
    nm = _NEXT_H2_RE.search(text, sec_start)
    if nm:
        sec_end = nm.start()

    # Real topic headings (exclude the "• Strength of Evidence" h5 grade lines).
    headings: list[tuple[int, str]] = []
    for h in _ES_HEADING_RE.finditer(text, sec_start, sec_end):
        title = h.group(1).strip()
        if 'strength of' in title.lower():
            continue
        headings.append((h.start(), title))

    starts = list(_ES_START_RE.finditer(text, sec_start, sec_end))
    if not starts:
        return []
    boundaries = sorted({s.start() for s in starts} | {hs for hs, _ in headings} | {sec_end})

    def topic_for(pos: int) -> str | None:
        best = None
        for hs, t in headings:
            if hs <= pos:
                best = t
            else:
                break
        return best

    nodes: list[dict] = []
    for mm in starts:
        pos = mm.start()
        nxt = min((b for b in boundaries if b > pos), default=sec_end)
        block = text[pos:nxt]
        strengths = [g.capitalize() for g in _STRENGTH_RE.findall(block)]
        grade = strengths[0] if strengths else None
        grade_raw = ("Strength of Evidence: " + "/".join(dict.fromkeys(strengths))
                     if strengths else None)
        es_text = _clean_es_block(block)
        if not es_text:
            continue
        topic = topic_for(pos) or "CQs and Corresponding ESs"
        paren = (mm.group(2) or "").strip()
        cont = " (continued)" if paren.lower() == "(continued)" else ""
        esid = f"ES{mm.group(1)}{cont}"
        num = _SUBSEC_NUM_RE.match(topic)
        prefix = num.group(1) if num else "3"
        nodes.append(C.make_pp_node(
            filename, TEMPLATE, section=topic, rec_number=f"{prefix}.{esid}",
            text=es_text, evidence_grade=grade, grade_raw=grade_raw,
            grading_system=EVIDENCE_QUALITY_SYSTEM))
    return nodes


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    parents: list[dict] = []
    for header_start, header_cells, data_rows in C.iter_tables(text):
        cls = C.classify_header(header_cells)
        if cls is None:
            continue
        heading = C.section_for(text, header_start) or "Recommendations"
        cor_i, loe_i, rec_i, ncols = cls['cor_idx'], cls['loe_idx'], cls['rec_idx'], cls['ncols']
        nhlbi_i = C.find_column(header_cells, "nhlbi grade")
        running_section = heading
        for row in data_rows:
            if len(row) < ncols:
                continue
            rec_cell, cor_cell = row[rec_i], row[cor_i]
            valid = C.is_valid_cor(cor_cell)
            cor = C.normalize_cor(cor_cell) if valid else None   # junk COR text -> ungraded, never passed through
            m = C.ORDINAL_RE.match(rec_cell)
            ordinal = m.group(1) if m else None
            # Neither a valid COR nor a leading ordinal: this is either a sub-section
            # banner (title smeared across the row) or an unnumbered value statement.
            # A value statement is a full sentence ending in "."; a banner is a short
            # title without terminal punctuation -> becomes the running section_title.
            if not valid and ordinal is None:
                if not rec_cell.rstrip().endswith('.'):
                    if rec_cell.strip():
                        running_section = rec_cell.strip()
                    continue
                # else: fall through and keep as an ungraded value-statement rec
            nhlbi = row[nhlbi_i].strip() if (nhlbi_i is not None and nhlbi_i < len(row)) else ""
            # Guard against OCR-garbled rows (e.g. rec 3b, where the recommendation text
            # is duplicated across every column): a COR/LOE cell that holds prose rather
            # than a short grade token must not bleed the sentence into grade_raw. A real
            # grade cell is short (<= ~18 chars: "IIa", "III: No Benefit", "B (up to 1 y)").
            def _grade_cell(v: str) -> str:
                v = (v or "").strip()
                return v if len(v) <= 18 else ""
            cor_disp, loe_disp = _grade_cell(cor_cell), _grade_cell(row[loe_i])
            grade_raw = f"COR {cor_disp} / LOE {loe_disp}"
            if nhlbi and len(nhlbi) <= 30:
                grade_raw += f" / NHLBI {nhlbi}"
            parents.append(C.make_rec_node(
                filename, TEMPLATE, section=running_section,
                rec_number=ordinal if ordinal else f"pos{len(parents) + 1}",
                text=rec_cell, cor=cor, loe=C.clean_loe(loe_disp), grade_raw=grade_raw,
            ))
    # Section 3 Evidence Statements (graded practice_points) follow the Table-4 recs
    # in document order.
    parents.extend(evidence_statements(text, filename))
    return parents


def process_file(path, encoder):
    return C.process_file(path, encoder, TEMPLATE, build_parent_nodes)


def main():
    C.run_main("AHA/ACC pre-modular NHLBI 5-column pipeline", TEMPLATE, build_parent_nodes)


if __name__ == "__main__":
    main()
