"""AACE US (American Association of Clinical Endocrinology) chunking pipeline.

Supports two document layouts dispatched in ``build_parent_nodes``:
  1. Recommendations-with-Evidence-Base layouts (``Recommendation N.N.N.`` + grade line +
     evidence prose split into practice-point child nodes).
  2. R#/GRADE layouts (``Recommendation N`` or ``R#`` labels with inline GRADE tags).

Usage:
    python -m pipelines.aace_us [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "AACE_US"
TEMPLATE = "aace_us"


# ══════════════════════════════════════════════════════════════════════════════
# Family 2: R#/GRADE extractor (the non-NAFLD docs)
# ══════════════════════════════════════════════════════════════════════════════

_KEYWORD_ITEM_RE = re.compile(r'(?m)^Recommendation\s+(?P<num>\d+)\.\s+(?=[A-Z(])')

# "RN." / "RN.N" / "RN.N.N" labels, whether at a line start or jammed mid-
# paragraph inside a mangled table cell (hence no ^ anchor) -- followed by
# whitespace then a capital letter, to avoid matching stray "R" mentions.
_R_ITEM_RE = re.compile(r'\bR(?P<num>\d{1,2}(?:\.\d+){0,3})\.?\s+(?=[A-Z])')

_REC_LANGUAGE_RE = re.compile(
    r'\b(should|must|may consider|recommends?|suggests?|is recommended)\b', re.IGNORECASE
)


def _looks_like_recommendation(text_from_match: str) -> bool:
    """Check that a bare R label introduces a recommendation, using the same check as kdigo.py."""
    first_line = text_from_match.split('\n', 1)[0]
    if len(first_line) > 80:
        return True
    window = text_from_match[:600]
    if _REC_LANGUAGE_RE.search(window):
        return True
    if grading.parse_aace_grade_bel(window)[2]:
        return True
    return False


def find_boundaries(text: str) -> list[tuple[int, str]]:
    candidates: list[tuple[int, str]] = []

    keyword_spans: list[tuple[int, int]] = []
    for m in _KEYWORD_ITEM_RE.finditer(text):
        candidates.append((m.start(), m.group('num')))
        keyword_spans.append((m.start(), m.end()))

    for m in _R_ITEM_RE.finditer(text):
        if any(start <= m.start() < end for start, end in keyword_spans):
            continue
        candidate_text = text[m.start():m.start() + 700]
        if not _looks_like_recommendation(candidate_text):
            continue
        candidates.append((m.start(), m.group('num')))

    candidates.sort(key=lambda c: c[0])
    return candidates


def _make_parent(chunk: str, filename: str, section_title: str | None, rec_number: str | None,
                 node_kind: str, cor: str | None, grade: str | None, grade_raw: str | None,
                 grading_system: str | None) -> dict:
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': chunk,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': section_title,
            'rec_number': rec_number,
            'node_kind': node_kind,
            'class_of_recommendation': cor,
            'evidence_grade': grade,
            'grade_raw': grade_raw,
            'grading_system': grading_system,
            'char_count': len(chunk),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        }
    }


def _build_r_grade(text: str, filename: str) -> list[dict]:
    """Original R#/GRADE extractor: front matter + boundary-sliced parents, grade
    resolved by trying both AACE parsers. No practice_point children."""
    boundaries = find_boundaries(text)
    parents = []

    if not boundaries:
        return parents

    # Front matter (everything before the first recommendation) is dropped.
    for i, (pos, num) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        chunk = text[pos:end].strip()
        if not chunk:
            continue

        # Trim trailing bundled content (tables, review prose, or -- for the last
        # rec -- the whole document tail) to the recommendation STATEMENT: up to the
        # first blank line. The grade is parsed from the statement, where AACE's bare-R
        # CPGs carry the inline "(Grade B; BEL 1)" tag.
        m = re.search(r'\n\s*\n', chunk)
        statement = chunk[:m.start()].strip() if m else chunk

        cor, grade, grade_raw = grading.parse_aace_grade(statement)
        grading_system = 'AACE_Strength_Certainty' if grade_raw else None
        if not grade_raw:
            cor, grade, grade_raw = grading.parse_aace_grade_bel(statement)
            if grade_raw:
                grading_system = 'AACE_Grade_BEL'

        section_title = f"Recommendation {num}" if num else "Front Matter"
        parents.append(_make_parent(statement, filename, section_title, num, "recommendation",
                                    cor, grade, grade_raw, grading_system))

    return parents


# ══════════════════════════════════════════════════════════════════════════════
# Family 1: spelled-out "Recommendation N" + evidence-block extractor
# ══════════════════════════════════════════════════════════════════════════════
# Covers docs written in the AACE house style where each recommendation is a
# spelled-out "Recommendation N[.N.N]" unit (plain OR a #-heading) followed by an
# evidence block ("Evidence Base." or "### Summary of the Evidence"): NAFLD,
# Pharmacologic Dyslipidemia, Advanced Technology. Front matter is dropped; the
# statement, grade, and evidence are separated; the evidence is split into labelled
# practice points; and a combined evidence block covering a run of recs is emitted
# ONCE as shared section context (parent_id=None), grouped with all its recs by a
# common section_title -- the ESC model.

# The "Recommendations[ with Evidence Base]" section heading; front matter precedes it.
_REC_SECTION_RE = re.compile(
    r'(?m)^#{1,6}[ \t]+Recommendations(?:[ \t]+[Ww]ith[ \t]+Evidence[ \t]+Base)?[ \t]*$')

# A recommendation: the spelled-out word "Recommendation" + a 1- to 4-part number, at
# a line start (optionally #-headed, e.g. "##### Recommendation 1.1.1") OR immediately
# after a "?" (the Q-header/rec merged line, "Q2.4 ...NAFLD? Recommendation 2.4.1.").
# The plural "Recommendations" and the short cross-reference "R2.1.1" never match.
_REC_RE = re.compile(
    r'(?m)(?:^#{0,6}[ \t]*|\?[ \t])(?P<rec>Recommendation[ \t]+(?P<num>\d+(?:\.\d+)*)\.?)(?=[ \t]|$)')

# A Q-section header line: "Q2.1 Which Adults ...?" possibly with a leading #-marker.
# May be merged onto a Recommendation line (trimmed to the question at emit time).
_Q_RE = re.compile(r'(?m)^#{0,6}\s*(Q\d+\.\d+\b[^\n]*)$')

# A topic/section-break heading that ends a preceding evidence block (a new chapter or
# a summary table), matched by known AACE section titles so it never cuts an evidence
# sub-heading (Table N, Causes, Summary OF THE Evidence) by mistake.
_TOPIC_RE = re.compile(
    r'(?m)^#{2,6}[ \t]+(?:Summary of Recommendations|Diagnosis|Management|Treatment|'
    r'Prevention|Screening|Monitoring|Conclusions|Formulation|Introduction|Methods|'
    r'Rationale for|Executive Summary|Appendix)\b[^\n]*$')

# A standalone grade line following a rec (with or without a leading #-marker).
_GRADE_LINE_RE = re.compile(r'(?m)^#{0,6}\s*(Grade\s+[A-D];[^\n]*)$')

# The paragraph marker that opens a rec's evidence block: "Evidence Base." (NAFLD/
# Advanced Technology) or "Summary of the Evidence" (Dyslipidemia), plain or #-headed.
_EB_MARKER_RE = re.compile(r'(?m)^#{0,6}[ \t]*(?:Evidence Base|Summary of the Evidence)\b')

# Any markdown heading -- used to split an evidence block into labelled sections.
_HEADING_ANY_RE = re.compile(r'(?m)^#{1,6}\s+(.+?)\s*$')

# Noise to strip from Evidence Base prose.
_CODEFENCE_RE = re.compile(r'```.*?```', re.DOTALL)        # incl. ```mermaid
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')


def _strip_noise(s: str) -> str:
    s = _CODEFENCE_RE.sub(' ', s)
    s = _NONTEXT_RE.sub('', s)
    s = _IMG_RE.sub('', s)
    s = _PAGE_RE.sub('', s)
    return s


def _clean_eb(block: str) -> str:
    """Keep prose, lists, and tables from an Evidence Base section.

    Drop headings, figure lines, and page markers. Preserve the remaining
    wording and footnotes for source grounding.
    """
    out = []
    for para in re.split(r'\n\s*\n', _strip_noise(block)):
        p = " ".join(para.split())
        if not p or p.startswith('#'):
            continue
        out.append(p)
    return "\n".join(out).strip()


def _split_eb_sections(block: str) -> list[tuple[str | None, str]]:
    """Split an Evidence Base block at Markdown subheadings.

    Return (heading, text) pairs for practice-point children. Text before the
    first subheading has heading=None.
    """
    heads = list(_HEADING_ANY_RE.finditer(block))
    if not heads:
        content = _clean_eb(block)
        return [(None, content)] if content else []
    sections: list[tuple[str | None, str]] = []
    intro = _clean_eb(block[:heads[0].start()])
    if intro:
        sections.append((None, intro))
    for i, m in enumerate(heads):
        seg_end = heads[i + 1].start() if i + 1 < len(heads) else len(block)
        title = m.group(1).strip().lstrip('#').strip()
        content = _clean_eb(block[m.end():seg_end])
        if content:
            sections.append((title, content))
    return sections


def _child_node(parent_id: str, filename: str, section: str | None,
                rec_number: str | None, text: str) -> dict:
    """A practice_point child linked to a recommendation by parent_id -- carries one
    labelled section of the rec's Evidence Base."""
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'child',
        'text': text,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': section,
            'rec_number': rec_number,
            'node_kind': 'practice_point',
            'class_of_recommendation': None,
            'evidence_grade': None,
            'grade_raw': None,
            'grading_system': None,
            'char_count': len(text),
            'token_count': None,
            'parent_id': parent_id,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


def _qmap(sec: str) -> list[tuple[int, str]]:
    """(position, question-text) for every Q-header in the section, in order. The
    question is trimmed to its '?' (drops a Recommendation merged onto the same line)."""
    out = []
    for m in _Q_RE.finditer(sec):
        q = m.group(1).strip()
        if '?' in q:
            q = q[:q.index('?') + 1]
        out.append((m.start(), q))
    return out


def _q_for(pos: int, qmap: list[tuple[int, str]]) -> str | None:
    """The nearest Q-header at or before pos -- a rec's section_title."""
    title = None
    for qpos, q in qmap:
        if qpos <= pos:
            title = q
        else:
            break
    return title


def _parse_grade(grade_src: str) -> tuple[str | None, str | None, str | None, str | None]:
    """(cor, grade, grade_raw, grading_system) from a grade line / rec sentence: the
    AACE Grade/BEL vocabulary first, then the newer strength/certainty vocabulary."""
    cor, grade, raw = grading.parse_aace_grade_bel(grade_src)
    if raw:
        return cor, grade, raw, 'AACE_Grade_BEL'
    cor, grade, raw = grading.parse_aace_grade(grade_src)
    if raw:
        return cor, grade, raw, 'AACE_Strength_Certainty'
    return None, None, None, None


def _structural_cut(eb_block: str) -> int | None:
    """Offset of the first Q-header or topic/section-break heading inside an evidence
    block (a boundary the block must not swallow) -- skips offset 0 so the block's own
    "Summary of the Evidence" marker line is not treated as a cut. Else None."""
    cuts = [m.start() for m in (_Q_RE.search(eb_block), _TOPIC_RE.search(eb_block)) if m and m.start() > 0]
    return min(cuts) if cuts else None


def _statement_and_grade(span: str, ev_start: int | None):
    """From a rec's span, return (statement_text, cor, grade, grade_raw, grading_system).
    The statement runs up to the evidence marker; its grade is a standalone Grade line
    if present, else parsed inline from the statement sentence."""
    region = span[:ev_start] if ev_start is not None else span
    gm = _GRADE_LINE_RE.search(region)
    if gm:
        statement, grade_src = region[:gm.start()], gm.group(1)
    else:
        statement = grade_src = region                      # inline grade(s), if any
    cor, grade, raw, gsys = _parse_grade(grade_src)
    return " ".join(statement.split()).strip(), cor, grade, raw, gsys


def _rec_section_start(text: str) -> int:
    """Offset where the recommendations section begins (front matter precedes it):
    the "Recommendations[ with Evidence Base]" heading with the most recs after it,
    else the first recommendation."""
    recs = list(_REC_RE.finditer(text))
    hdrs = list(_REC_SECTION_RE.finditer(text))
    if hdrs:
        best = max(hdrs, key=lambda h: sum(1 for r in recs if r.start('rec') > h.start()))
        return best.start()
    return recs[0].start('rec') if recs else 0


def _build_evidence_base(text: str, filename: str) -> list[dict]:
    """Parse a document with spelled-out recommendation labels and grade lines.

    Skip front matter. Give each recommendation its own evidence children.
    When an evidence block covers several recommendations, emit it once as
    section context with parent_id=None.
    """
    sec = text[_rec_section_start(text):]                    # front matter dropped
    qmap = _qmap(sec)
    doc_has_q = bool(qmap)

    recs = [(m.start('rec'), m.group('num')) for m in _REC_RE.finditer(sec)]

    # Group recs by the evidence block that covers them: accumulate consecutive recs
    # until one carries an evidence marker; that block covers the whole accumulated run.
    groups: list[list[dict]] = []
    cur: list[dict] = []
    for i, (pos, num) in enumerate(recs):
        end = recs[i + 1][0] if i + 1 < len(recs) else len(sec)
        span = sec[pos:end]
        ev = _EB_MARKER_RE.search(span)
        cur.append({'pos': pos, 'num': num, 'span': span, 'ev': ev})
        if ev:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    out: list[dict] = []
    for group in groups:
        nums = [r['num'] for r in group]
        if doc_has_q:
            section_title = _q_for(group[0]['pos'], qmap) or f"Recommendation {nums[0]}"
        elif len(nums) > 1:
            section_title = f"Recommendations {nums[0]}–{nums[-1]}"
        else:
            section_title = f"Recommendation {nums[0]}"

        for r in group:
            stmt, cor, grade, raw, gsys = _statement_and_grade(
                r['span'], r['ev'].start() if r['ev'] else None)
            r['node'] = _make_parent(stmt, filename, section_title, r['num'],
                                     "recommendation", cor, grade, raw, gsys)
            out.append(r['node'])

        last = group[-1]
        if not last['ev']:
            continue
        eb_block = last['span'][last['ev'].start():]
        cut = _structural_cut(eb_block)
        if cut is not None:
            eb_block = eb_block[:cut]
        sections = _split_eb_sections(eb_block)

        if len(group) == 1:
            # The rec's own evidence -> labelled children nested under it.
            rec = group[0]['node']
            for label, content in sections:
                out.append(_child_node(rec['node_id'], filename,
                                       label or section_title, group[0]['num'], content))
        else:
            # One combined block covering the run -> shared section context (ESC model):
            # emitted once, parent_id=None, grouped with every rec via section_title.
            for label, content in sections:
                node_text = f"{label}\n\n{content}" if label else content
                out.append(_make_parent(node_text, filename, section_title, None,
                                        "practice_point", None, None, None, None))

    return out


# ══════════════════════════════════════════════════════════════════════════════
# Dispatch + framework glue
# ══════════════════════════════════════════════════════════════════════════════

def build_parent_nodes(text: str, filename: str) -> list[dict]:
    """Choose the parser based on the document's recommendation labels.

    At least two spelled-out recommendation labels select the Evidence Base
    parser. The R#/GRADE parser handles the older bare-R layout.
    """
    if len(_REC_RE.findall(text)) >= 2:
        return _build_evidence_base(text, filename)
    return _build_r_grade(text, filename)


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    nodes = build_parent_nodes(raw_text, path.name)

    out: list[dict] = []
    for n in nodes:
        n['metadata']['token_count'] = tokens.count_tokens(n['text'], encoder)
        out.append(n)
        # Only token-chunk a genuinely oversized node; short nodes get no lone child.
        if (n['metadata']['token_count'] or 0) > CHUNK_MAX:
            out.extend(chunk_parent(n, encoder))
    return out


def main():
    parser = io_utils.build_arg_parser("AACE US chunking pipeline")
    args = parser.parse_args()

    manifest_df = io_utils.load_manifest(args.manifest)
    files = io_utils.discover_files(manifest_df, TEMPLATE, io_utils.CORPUS_ROOT, args.files, args.limit)
    encoder = tokens.get_encoder()

    print(f"Processing {len(files)} {TEMPLATE} files...")
    for path in files:
        nodes = process_file(path, encoder)
        if args.dry_run:
            io_utils.print_dry_run_summary(path, nodes)
        else:
            out_path = io_utils.export_nodes(nodes, path, args.out_dir)
            print(f"  {path.name} -> {out_path.name} ({len(nodes)} nodes)")


if __name__ == "__main__":
    main()
