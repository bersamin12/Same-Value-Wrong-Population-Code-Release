"""KDIGO (Kidney Disease: Improving Global Outcomes) chunking pipeline.

Handles both classic inline-rationale and modern grouped-rationale KDIGO layouts,
extracting hierarchically numbered Recommendation and Practice Point statements
with GRADE tags and deduplicating upfront summary restatements.

Usage:
    python -m pipelines.kdigo [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "KDIGO"
TEMPLATE = "kdigo"

# ── boundary anchors ────────────────────────────────────────────────────────
# Keyworded items: optional table-cell "| ", heading "#", or bold "**" marker
# allowed before the keyword; numbering runs up to 5 deep (e.g. 10.2.3.1.1).
_KEYWORD_ITEM_RE = re.compile(
    r'(?m)^(?:\|\s*)?(?:#{1,6}\s+)?(?:\*{0,2})?'
    r'(?P<kind>Recommendation|Practice Point)\s*'
    r'(?P<num>\d+(?:\.\d+){1,4})[.:]\s+(?=[A-Z(])'
)
# Bare-numeric items (no keyword, no heading marker) -- older KDIGO guidelines.
# The trailing "." / ":" is OPTIONAL: the up-front SUMMARY restatement prints
# "3.1.1." (period) but the detailed RATIONALE-body copy (the one with adjacent
# rationale) prints "3.1.1 We recommend…" with NO period -- requiring the
# punctuation matched only the summary copy and stranded every rationale.
_BARE_ITEM_RE = re.compile(
    r'(?m)^(?P<num>\d+(?:\.\d+){1,3})[.:]?\s+(?=[A-Z(])'
)
_APPENDIX_RE = re.compile(
    r'(?m)^#{1,6}\s+Methods?\s+for\s+[Gg]uideline\s+[Dd]evelopment'
    r'|^#{1,6}\s+References?\s*$'
    r'|^#{1,6}\s+Biographic\s+and\s+[Dd]isclosure'
)
# Modern docs carry a clean "Summary of recommendation statements and practice
# points" section: subsection heading -> Recommendation -> its Practice Points,
# back-to-back and verbatim. When present we parse ONLY that section (rec first,
# then the Practice Points linked to it) and ignore the scattered detailed body.
_SUMMARY_SECTION_RE = re.compile(
    r'(?m)^#{1,6}\s+Summary of recommendation statements and practice points', re.IGNORECASE)
# The summary ends where the detailed body begins -- marked by the first
# per-rec rationale heading, which never appears inside the compact summary.
# (Bounding on "next # heading" fails: some summaries use "# CHAPTER 1" markers.)
_DETAIL_HEAD_RE = re.compile(
    r'(?m)^#{1,6}\s+(?:Key\s+information|Rationale|Balance\s+of\s+benefits\s+and\s+harms)', re.IGNORECASE)
_REC_LANGUAGE_RE = re.compile(
    r'\b(we recommend|we suggest|it is reasonable|not graded)\b', re.IGNORECASE)

# ── section titles ──────────────────────────────────────────────────────────
# A real chapter/section heading carries a number ("#### Chapter 3.1: Diagnosis…"
# or "### 1.2.2 Guidance…"). Block-local headings (RATIONALE, Key information …)
# are NOT sections and are excluded so section_title is the enclosing chapter.
_SECTION_HEADING_RE = re.compile(
    r'(?m)^#{1,6}\s+(?:Chapter\s+)?(?P<num>\d+(?:\.\d+)*)[:.]?\s+(?P<title>.+?)\s*$')
_HEADING_ANY_RE = re.compile(r'(?m)^#{1,6}\s+(.+?)\s*$')

# ── grade tags ──────────────────────────────────────────────────────────────
# Standard "(1C)" is handled by grading.parse_kdigo_grade. HCV OCR renders the
# leading "1" as "I"/"l"/"i"; recover that (KDIGO-only, so it can't corrupt
# other orgs). Strength 1|I|l|i -> strong, 2 -> weak.
_OCR_GRADE_RE = re.compile(r'\((?P<s>[12Iil])(?P<g>[A-D])\)')
# Any KDIGO grade tag (standard or OCR), used to find where a statement ends.
_ANY_GRADE_RE = re.compile(r'\([12Iil][A-D]\)')

# ── noise to strip from prose ───────────────────────────────────────────────
_CODEFENCE_RE = re.compile(r'```.*?```', re.DOTALL)        # incl. ```mermaid
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')
_FIGCAP_RE = re.compile(
    r'^(Figure|Table|Central\s+Illustration|Supplementary)\s+\S+\s*[|.]', re.IGNORECASE)


def _parse_grade_any(text: str) -> tuple[str | None, str | None, str | None]:
    """KDIGO grade from the leading text: standard "(1C)" first, then the
    OCR-mangled "(IC)"/"(lC)" fallback (HCV doc). Returns (cor, grade, raw)."""
    cor, grade, raw = grading.parse_kdigo_grade(text)
    if raw:
        return cor, grade, raw
    m = _OCR_GRADE_RE.search(text)
    if not m:
        return None, None, None
    strength = "weak" if m.group('s') == '2' else "strong"   # 1|I|l|i -> strong
    return strength, m.group('g'), m.group(0)


def _strip_noise(s: str) -> str:
    s = _CODEFENCE_RE.sub(' ', s)
    s = _NONTEXT_RE.sub('', s)
    s = _IMG_RE.sub('', s)
    s = _PAGE_RE.sub('', s)
    return s


def _clean_prose(block: str) -> str:
    """Keep the substantive prose paragraphs of a block: drop code/figures/page
    markers, table rows, headings, and short caption lines."""
    keep = []
    for para in re.split(r'\n\s*\n', _strip_noise(block)):
        p = " ".join(para.split())
        if not p or p.startswith('|') or p.startswith('#'):
            continue
        if _FIGCAP_RE.match(p):
            continue
        if len(p) >= 40:
            keep.append(p)
    return "\n\n".join(keep).strip()


def _looks_like_recommendation(text_from_match: str) -> bool:
    """Check whether a bare-numeric anchor starts a recommendation.

    Use the first line's length, recommendation wording, or grade tag.
    Looking farther ahead can misclassify a short heading when a real
    recommendation follows it.
    """
    first_line = text_from_match.split('\n', 1)[0]
    if len(first_line) > 100:
        return True
    if _REC_LANGUAGE_RE.search(first_line):
        return True
    if _parse_grade_any(first_line)[2]:
        return True
    return False


def _section_map(text: str) -> dict[str, str]:
    """{numeric-prefix -> full heading text} for every numbered chapter/section
    heading, so a rec's section_title can be found by longest-prefix match on
    its rec_number (robust when the rec body is far from its chapter heading)."""
    smap: dict[str, str] = {}
    for m in _SECTION_HEADING_RE.finditer(text):
        num = m.group('num')
        full = m.group(0).lstrip('#').strip()
        smap[num] = full          # last occurrence (detailed body) wins
    return smap


def _nearest_section_heading(text: str, pos: int) -> str | None:
    """Text of the last real (numbered, non-block-local) section heading before
    pos -- used for context nodes that have no rec_number."""
    last = None
    for m in _SECTION_HEADING_RE.finditer(text, 0, pos):
        last = m.group(0).lstrip('#').strip()
    return last


def _section_for(num: str | None, smap: dict[str, str], text: str, pos: int) -> str | None:
    """Best section_title for a rec: longest-prefix match of its number against
    the chapter map, else the nearest preceding section heading."""
    if num:
        parts = num.split('.')
        for cut in range(len(parts), 0, -1):
            key = '.'.join(parts[:cut])
            if key in smap:
                return smap[key]
    return _nearest_section_heading(text, pos)


def _statement_end(chunk: str) -> int:
    """Offset in `chunk` where the recommendation statement ends: after the
    sentence carrying the LAST grade tag in the leading region, else at the first
    blank line."""
    grades = list(_ANY_GRADE_RE.finditer(chunk[:700]))
    if grades:
        end = grades[-1].end()
        m = re.search(r'\.\s', chunk[end:end + 400])
        return end + (m.end() if m else 0)
    m = re.search(r'\n\s*\n', chunk)
    return m.start() if m else len(chunk)


def _split_statement_rationale(chunk: str) -> tuple[str, str]:
    """Split a classic rec chunk into (statement, rationale). Rationale is the
    cleaned prose that follows the statement (headings/tables/figures dropped)."""
    stmt_end = _statement_end(chunk)
    statement = " ".join(chunk[:stmt_end].split()).strip()
    statement = re.sub(r'^[#>|*\s]+', '', statement).strip()   # drop leading table/md markers
    rationale = _clean_prose(chunk[stmt_end:])
    return statement, rationale


def _split_rationale_sections(block: str) -> list[tuple[str | None, str]]:
    """Split a rationale block at Markdown subheadings for practice-point children.

    Return (heading, prose) pairs. Leading prose has heading=None. Numbered
    chapter headings terminate the block before this function sees it.
    """
    heads = list(_HEADING_ANY_RE.finditer(block))
    if not heads:
        prose = _clean_prose(block)
        return [(None, prose)] if prose else []
    sections: list[tuple[str | None, str]] = []
    intro = _clean_prose(block[:heads[0].start()])
    if intro:
        sections.append((None, intro))
    for i, m in enumerate(heads):
        seg_end = heads[i + 1].start() if i + 1 < len(heads) else len(block)
        title = m.group(1).strip().lstrip('#').strip()
        prose = _clean_prose(block[m.end():seg_end])
        if prose:
            sections.append((title, prose))
    return sections


def _make_parent(chunk: str, filename: str, section_title: str | None, rec_number: str | None,
                 node_kind: str, cor: str | None, grade: str | None, grade_raw: str | None) -> dict:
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
            'grading_system': 'KDIGO_GRADE' if grade_raw else None,
            'char_count': len(chunk),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        }
    }


def _child_node(parent_id: str, filename: str, section: str | None,
                rec_number: str | None, text: str) -> dict:
    """A practice_point child linked to a recommendation by parent_id -- carries
    a classic rec's rationale prose OR a modern Practice Point statement."""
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


def _num_key(num: str | None) -> tuple:
    """Numeric sort key for a rec_number ('3.1.10' after '3.1.2')."""
    try:
        return tuple(int(x) for x in (num or '').split('.'))
    except ValueError:
        return (9999,)


def _rationale_len(node: dict) -> int:
    return sum(len(p) for _, p in node.get('_rationale_sections') or [])


def _merge_grade(keep: dict, other: dict) -> None:
    """If `keep` has no grade but a duplicate copy `other` does, carry the grade
    over -- KDIGO prints the grade in one copy but sometimes drops it in another."""
    km, om = keep['metadata'], other['metadata']
    if not km.get('grade_raw') and om.get('grade_raw'):
        for f in ('class_of_recommendation', 'evidence_grade', 'grade_raw', 'grading_system'):
            km[f] = om[f]


# ── MODERN family: parse the clean "Summary of recommendation statements and
#    practice points" section (recommendation first, then its practice points) ──
def _build_modern(text: str, filename: str, smap: dict[str, str]) -> list[dict]:
    sm = _SUMMARY_SECTION_RE.search(text)
    start = sm.end()
    det = _DETAIL_HEAD_RE.search(text, start)     # summary ends where the detailed body begins
    end = det.start() if det else len(text)
    region = text[start:end]

    items: list[tuple[int, str, str | None]] = []
    for m in _KEYWORD_ITEM_RE.finditer(region):
        kind = 'recommendation' if m.group('kind').lower().startswith('recommendation') else 'practice_point'
        items.append((m.start(), kind, m.group('num')))
    for m in _SECTION_HEADING_RE.finditer(region):
        items.append((m.start(), 'section', None))
    items.sort(key=lambda c: c[0])

    nodes: list[dict] = []
    seen: set[tuple[str, str]] = set()            # (kind, num) -> keep first (region-overrun guard)
    current_rec: dict | None = None
    current_section: str | None = None
    for i, (pos, kind, num) in enumerate(items):
        seg_end = items[i + 1][0] if i + 1 < len(items) else len(region)
        chunk = region[pos:seg_end].strip()
        if kind == 'section':
            current_section = chunk.split('\n', 1)[0].lstrip('#').strip()
            current_rec = None                    # practice points link only within their subsection
            continue
        if num and (kind, num) in seen:
            continue
        if num:
            seen.add((kind, num))
        statement, _ = _split_statement_rationale(chunk)
        section = _section_for(num, smap, text, start + pos) or current_section
        if kind == 'recommendation':
            cor, grade, grade_raw = _parse_grade_any(statement)
            rec = _make_parent(statement, filename, section, num, "recommendation", cor, grade, grade_raw)
            current_rec = rec
            nodes.append(rec)
        else:  # practice_point -> child of the current recommendation, else standalone
            if current_rec is not None:
                nodes.append(_child_node(current_rec['node_id'], filename, section, num, statement))
            else:
                nodes.append(_make_parent(statement, filename, section, num, "practice_point", None, None, None))
    return nodes


# ── CLASSIC family: numbered statements in the detailed body, each with its
#    rationale prose split off as a linked child (front matter/summary dropped) ──
def _classic_boundaries(text: str) -> list[tuple[int, str, str | None]]:
    """Bare-numeric statements (validated) + numbered-heading terminators."""
    candidates: list[tuple[int, str, str | None]] = []
    for m in _BARE_ITEM_RE.finditer(text):
        if _looks_like_recommendation(text[m.start():m.start() + 700]):
            candidates.append((m.start(), 'bare', m.group('num')))
    candidates.extend((m.start(), 'section', None) for m in _SECTION_HEADING_RE.finditer(text))
    for m in _APPENDIX_RE.finditer(text):
        candidates.append((m.start(), 'appendix', None))
    candidates.sort(key=lambda c: c[0])
    return candidates


def _content_start(text: str, boundaries: list[tuple[int, str, str | None]]) -> int:
    """Offset where the detailed content begins: the chapter heading preceding
    the FIRST recommendation that is followed by real rationale prose. Everything
    before (title pages, intro chapters, the up-front Summary of Recommendations
    that restates every rec) is dropped."""
    for i, (pos, kind, num) in enumerate(boundaries):
        if kind != 'bare':
            continue
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        _, rationale = _split_statement_rationale(text[pos:end])
        if len(rationale) >= 400:
            heads = [m.start() for m in _SECTION_HEADING_RE.finditer(text, 0, pos + 1)]
            return heads[-1] if heads else pos
    return 0


def _build_classic(text: str, filename: str, smap: dict[str, str]) -> list[dict]:
    boundaries = _classic_boundaries(text)
    cstart = _content_start(text, boundaries)
    boundaries = [b for b in boundaries if b[0] >= cstart]

    recs: dict[str, dict] = {}
    for i, (pos, kind, num) in enumerate(boundaries):
        if kind != 'bare':
            continue                              # section/appendix are terminators only
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        chunk = text[pos:end].strip()
        if not chunk:
            continue
        statement = " ".join(chunk[:_statement_end(chunk)].split()).strip()
        statement = re.sub(r'^[#>|*\s]+', '', statement).strip()
        sections = _split_rationale_sections(chunk[_statement_end(chunk):])
        cor, grade, grade_raw = _parse_grade_any(statement)
        section = _section_for(num, smap, text, pos)
        node = _make_parent(statement, filename, section, num, "recommendation", cor, grade, grade_raw)
        node['_rationale_sections'] = sections
        prev = recs.get(num)
        if prev is None:
            recs[num] = node
        elif _rationale_len(node) > _rationale_len(prev):
            _merge_grade(node, prev)
            recs[num] = node
        else:
            _merge_grade(prev, node)

    out: list[dict] = []
    for rec in sorted(recs.values(), key=lambda n: _num_key(n['metadata']['rec_number'])):
        sections = rec.pop('_rationale_sections', None) or []
        out.append(rec)
        m = rec['metadata']
        for subhead, prose in sections:
            # sub-heading labels the section; the intro prose keeps the rec's chapter title
            sec_title = subhead or m['section_title']
            out.append(_child_node(rec['node_id'], filename, sec_title, m['rec_number'], prose))
    return out


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    """Dispatch by family: modern docs carry a clean summary section (recommendation
    -> its practice points); classic docs are parsed from the detailed body with
    per-rec rationale. Front matter and the up-front summary duplicates are dropped."""
    smap = _section_map(text)
    if _SUMMARY_SECTION_RE.search(text):
        return _build_modern(text, filename, smap)
    return _build_classic(text, filename, smap)


def process_file(path: Path, encoder, verbose: bool = False) -> list[dict]:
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
    parser = io_utils.build_arg_parser("KDIGO chunking pipeline")
    args = parser.parse_args()

    manifest_df = io_utils.load_manifest(args.manifest)
    files = io_utils.discover_files(manifest_df, TEMPLATE, io_utils.CORPUS_ROOT, args.files, args.limit)
    encoder = tokens.get_encoder()

    print(f"Processing {len(files)} {TEMPLATE} files...")
    for path in files:
        nodes = process_file(path, encoder, verbose=args.dry_run)
        if args.dry_run:
            io_utils.print_dry_run_summary(path, nodes)
        else:
            out_path = io_utils.export_nodes(nodes, path, args.out_dir)
            print(f"  {path.name} -> {out_path.name} ({len(nodes)} nodes)")


if __name__ == "__main__":
    main()
