"""ESC (European Society of Cardiology) chunking pipeline.

Parses markdown recommendation tables headed by Recommendations/Class/Level columns
into one parent node per row, drops aggregate summary/data tables, and attaches
preceding section rationale as context nodes.

Usage:
    python -m pipelines.esc [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ESC"
TEMPLATE = "esc"

_DOLLAR_MATH_RE = re.compile(r'\$[^$]*\$')

# --- Table-caption classification --------------------------------------------------------------
# ESC recommendations live in per-topic tables. Newer (2022+) guidelines caption each as
# "Recommendation Table N" followed by a dash and "Recommendations for <topic>"; older (2015-21) ones use a plain
# descriptive caption ("Recommendations for <topic>", "Pharmacological treatments indicated in ...").
# We must (a) DROP aggregate summary tables that merely repeat recs ("New recommendations", "What
# to do"...), and (b) DROP bare data/figure tables ("Table 5 Intervention strategies ...").
_REC_TABLE_CAP_RE = re.compile(r'Recommendation\s+Table\s+(\d+)\s*[—–:-]+\s*(.+)', re.IGNORECASE)
_SUMMARY_CAP_RE = re.compile(
    r'(new recommendations|revised recommendations|changed recommendations|'
    r'what\s+(?:to|not\s+to)\s+do|what\s+is\s+new)', re.IGNORECASE)
_BARE_TABLE_CAP_RE = re.compile(r'^\s*(?:####\s*)?table\s+\d+\b', re.IGNORECASE)


def _caption_kind(title: str) -> tuple[str, int | None, str | None]:
    """Classify a table's caption -> (kind, table_no, topic). kind in
    {summary, data, numbered, plain}; summary/data are skipped by the caller."""
    t = (title or "").strip()
    if _SUMMARY_CAP_RE.search(t):
        return ("summary", None, None)
    m = _REC_TABLE_CAP_RE.search(t)
    if m:
        return ("numbered", int(m.group(1)), m.group(2).strip())
    if _BARE_TABLE_CAP_RE.match(t):
        # A bare "Table N ..." caption. Any table reaching here already HAS a Class/Level header
        # (that's how _find_table_header selected it), so a bare-captioned one that says
        # "recommendation" is a real recommendation table (e.g. focused updates whose single table is
        # captioned "Table 1 Suggested recommendation for ..."). Only a bare "Table N" WITHOUT
        # "recommendation" wording is treated as a data/figure table and dropped.
        if re.search(r'recommendation', t, re.IGNORECASE):
            return ("plain", None, t)
        return ("data", None, None)
    return ("plain", None, t)


def _clean_cell(cell: str) -> str:
    """Remove inline-math footnotes and nonletters before comparing a header cell.

    A Class/Level header requires an exact match after cleanup so mentions of
    class or level in ordinary data cells do not start a new table.
    """
    cell = _DOLLAR_MATH_RE.sub('', cell)
    return re.sub(r'[^a-zA-Z]', '', cell).lower()


_PAGE_COMMENT_RE = re.compile(r'^<!--\s*page\s+\d+\s*-->$', re.IGNORECASE)


def _classify_header(header_line: str) -> dict | None:
    """Locate the Class / Level / recommendation-text columns in a
    candidate header row. A header cell must be EXACTLY "class"/"level"
    once footnote markers and punctuation are stripped -- see _clean_cell."""
    cells_raw = header_line.strip().strip('|').split('|')
    cleaned = [_clean_cell(c) for c in cells_raw]
    if 'class' not in cleaned or 'level' not in cleaned:
        return None
    class_idx = cleaned.index('class')
    level_idx = cleaned.index('level')
    rec_idx = next((i for i in range(len(cleaned)) if i not in (class_idx, level_idx)), None)
    if rec_idx is None:
        return None
    return {'class_idx': class_idx, 'level_idx': level_idx, 'rec_idx': rec_idx, 'ncols': len(cells_raw)}


_TABLE_HEADER_RE = re.compile(r'(?m)^\|.*\|.*\|.*\|')


def _find_table_header(text: str, pos: int) -> re.Match | None:
    """Find the next line that's a markdown table row AND classifies as a
    Class/Level header (rather than doing a single big regex, since the
    header cell ordering/footnote markers vary too much for one pattern)."""
    for m in _TABLE_HEADER_RE.finditer(text, pos):
        if _classify_header(m.group(0)) is not None:
            return m
    return None


def _is_separator_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith('|'):
        return False
    cells = stripped.strip('|').split('|')
    return bool(cells) and all(re.fullmatch(r'[\s:-]+', c) for c in cells)


def _parse_table(text: str, header_start: int) -> tuple[list[dict], int]:
    """Parse one Class/Level table starting at `header_start`. Returns
    (rows, end_pos) where rows is a list of {class_raw, level_raw, text}.

    Usually the Class/Level header row is immediately followed by a
    "| --- | --- |" separator row. A handful of documents (e.g. "ESC 2022
    LM PCI", which merges two treatment-option column groups under a
    higher-level header) instead put the separator ABOVE the Class/Level
    row and data starts right below it -- so the separator is only
    consumed here if it's actually present."""
    lines = text[header_start:].splitlines(keepends=True)
    header_cols = _classify_header(lines[0]) if lines else None
    if header_cols is None:
        return [], header_start + (len(lines[0]) if lines else 0)

    consumed = len(lines[0])
    i = 1
    if i < len(lines) and _is_separator_row(lines[i]):
        consumed += len(lines[i])
        i += 1
    rows = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped.startswith('|'):
            break
        cells = [c.strip() for c in stripped.strip('|').split('|')]
        if len(cells) >= header_cols['ncols']:
            class_raw = cells[header_cols['class_idx']]
            level_raw = cells[header_cols['level_idx']]
            rec_text = cells[header_cols['rec_idx']]
            # Category-header rows baked into the table repeat identical
            # text in every cell -- not a real recommendation.
            if class_raw == level_raw == rec_text.strip():
                consumed += len(line)
                i += 1
                continue
            if rec_text.strip():
                rows.append({'class_raw': class_raw, 'level_raw': level_raw, 'text': rec_text})
        consumed += len(line)
        i += 1
    return rows, header_start + consumed


def _find_preceding_title(text: str, header_start: int) -> str:
    """Find the nearest preceding nonblank line that is neither a table row nor a page marker."""
    preceding = text[:header_start]
    lines = preceding.splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('|'):
            continue
        if _PAGE_COMMENT_RE.match(stripped):
            continue
        return stripped.lstrip('#').strip()
    return "Recommendations"


_CONTINUED_RE = re.compile(r'(?m)^\s*Continued\s*$', re.IGNORECASE)
# start of the post-table footnote / abbreviation block (marks the end of continuation recs):
# a "$ ^{a} $..." footnote, or an abbreviation-definition line "ABBR, lower-case gloss; ...".
_FOOTNOTE_START_RE = re.compile(r'^(?:\$\s*\^|[A-Z][A-Za-z0-9-]{1,7},\s+[a-z(])')
_NEXT_STRUCT_RE = re.compile(r'(?m)^\s*(?:#{1,4}\s|\|)')


def _continued_recs(text: str, table_end: int) -> list[str]:
    """Capture plain-text recommendation(s) spilled after a 'Continued' page-break marker
    (Class/Level stripped in the flattened markdown). Bounded by the next heading/table; stops at
    the footnote/abbreviation block. Grade is recovered later by the Stage-2 grade pass."""
    nxt = _NEXT_STRUCT_RE.search(text, table_end)
    region = text[table_end: nxt.start() if nxt else len(text)]
    cm = _CONTINUED_RE.search(region)
    if not cm:
        return []
    out = []
    for para in re.split(r'\n\s*\n', region[cm.end():]):
        p = " ".join(para.split())
        if not p:
            continue
        if _FOOTNOTE_START_RE.match(p):
            break                       # reached abbreviations / footnotes -> done
        if len(p) >= 30:                # a real recommendation sentence, not a stray fragment
            out.append(p)
    return out


_CHAPTER_HEADING_RE = re.compile(r'(?m)^#{1,2}\s+\d')   # "# N ..." / "## N ..." chapter heading


def _chapter_start(text: str, pos: int) -> int:
    """Offset of the nearest chapter heading (h1/h2 'N. Title') at or before pos (0 if none)."""
    last = 0
    for m in _CHAPTER_HEADING_RE.finditer(text, 0, pos):
        last = m.start()
    return last


_HEADING_LINE_RE = re.compile(r'(?m)^(#{1,6})\s+(.+?)\s*$')


def _clean_prose(block: str, title: str) -> str:
    """Keep the substantive prose paragraphs of a text block: drop table rows, page markers, the
    previous table's footnote/abbreviation block, and caption lines (table/summary/topic captions)."""
    keep = []
    for para in re.split(r'\n\s*\n', block):
        p = " ".join(para.split())
        if not p or p.startswith('|') or p.startswith('#'):
            continue
        if _PAGE_COMMENT_RE.match(p) or _FOOTNOTE_START_RE.match(p):
            continue
        cl = p.lstrip('#').strip()
        if (title and cl == title) or _REC_TABLE_CAP_RE.search(cl) \
                or _SUMMARY_CAP_RE.search(cl) or _BARE_TABLE_CAP_RE.match(cl):
            continue
        if len(p) >= 40:
            keep.append(p)
    return "\n\n".join(keep).strip()


def _topic_sections(text: str, start: int, end: int, title: str) -> list[tuple[str | None, str]]:
    """Split the prose preceding a table into (heading, prose) pairs in document order.

    Emit each nonempty pair as one practice point. Leading prose has no
    heading. Keep prose under table, summary, and topic captions without
    using the caption as its label.
    """
    region = text[start:end]
    heads = list(_HEADING_LINE_RE.finditer(region))
    segs: list[tuple[str | None, int, int]] = []
    if not heads or heads[0].start() > 0:
        segs.append((None, 0, heads[0].start() if heads else len(region)))
    for i, h in enumerate(heads):
        body_end = heads[i + 1].start() if i + 1 < len(heads) else len(region)
        head_txt = h.group(2).strip()
        if (title and head_txt == title) or _REC_TABLE_CAP_RE.search(head_txt) \
                or _SUMMARY_CAP_RE.search(head_txt) or _BARE_TABLE_CAP_RE.match(head_txt):
            head_txt = None            # a caption line, not a real sub-section label
        segs.append((head_txt, h.end(), body_end))

    out: list[tuple[str | None, str]] = []
    for heading, bs, be in segs:
        prose = _clean_prose(region[bs:be], title)
        if prose:
            out.append((heading, prose))
    return out


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    # Doc style: newer guidelines number their tables ("Recommendation Table N"). In those, keep
    # ONLY numbered tables (drops the front "New recommendations" summary + stray tables). Older
    # guidelines have no such numbering -> keep every genuine recommendation table (plain), still
    # dropping summary/data tables by caption.
    doc_is_numbered = bool(_REC_TABLE_CAP_RE.search(text))
    parents = []
    pos = 0
    seq = 0
    prev_end = 0
    while True:
        header_match = _find_table_header(text, pos)
        if not header_match:
            break
        rows, table_end = _parse_table(text, header_match.start())
        if not rows:
            pos = table_end
            continue

        title = _find_preceding_title(text, header_match.start())
        kind, table_no, topic = _caption_kind(title)

        keep = (kind == "numbered") if doc_is_numbered else (kind == "plain")
        if not keep:
            pos = table_end
            continue

        if table_no is None:                 # plain/older style -> synthesize a sequential number
            seq += 1
            table_no = seq
        section = topic or title

        # "Topic context" practice_points = the prose preceding this table (its chapter/subsection
        # rationale), from the previous table OR the chapter heading (whichever is later) up to the
        # table, SPLIT at its natural sub-headings into one context node per subsection. All share the
        # table's topic as section_title (so the explorer groups them together, context-then-recs) and
        # sit at section level (parent_id=None); the subsection heading is prepended to each node's text
        # so it's identifiable. Prose is never duplicated into each rec.
        prose_start = max(prev_end, _chapter_start(text, header_match.start()))
        for sub_pos, (heading, prose) in enumerate(
                _topic_sections(text, prose_start, header_match.start(), title), start=1):
            node_text = f"{heading}\n\n{prose}" if heading else prose
            parents.append({
                'node_id': str(uuid.uuid4()),
                'node_type': 'parent',
                'text': node_text,
                'metadata': {
                    'source_document': filename, 'organization': ORGANIZATION, 'template': TEMPLATE,
                    'section_title': section, 'rec_number': f"{table_no}.{sub_pos}",
                    'node_kind': 'practice_point',
                    'class_of_recommendation': None, 'evidence_grade': None,
                    'grade_raw': None, 'grading_system': None,
                    'char_count': len(node_text), 'token_count': None, 'parent_id': None,
                    'chunk_index': None, 'oversized': None, 'dedup_status': 'n/a',
                }
            })

        # in-table rows (graded) + any "Continued" page-break spills (grade recovered in Stage 2)
        items = [(r['text'], r['class_raw'] or None, r['level_raw'] or None) for r in rows]
        items += [(t, None, None) for t in _continued_recs(text, table_end)]

        for row_pos, (rtext, class_raw, level_raw) in enumerate(items, start=1):
            letter = chr(ord('a') + row_pos - 1) if row_pos <= 26 else f".{row_pos}"
            rec_number = f"{table_no}{letter}"
            grade_raw = (f"Class {class_raw} / Level {level_raw}"
                         if (class_raw or level_raw) else None)
            parents.append({
                'node_id': str(uuid.uuid4()),
                'node_type': 'parent',
                'text': rtext,
                'metadata': {
                    'source_document': filename,
                    'organization': ORGANIZATION,
                    'template': TEMPLATE,
                    'section_title': section,
                    'rec_number': rec_number,
                    'node_kind': 'recommendation',
                    'class_of_recommendation': class_raw,
                    'evidence_grade': level_raw,
                    'grade_raw': grade_raw,
                    'grading_system': 'ESC_ClassLevel',
                    'char_count': len(rtext),
                    'token_count': None,
                    'parent_id': None,
                    'chunk_index': None,
                    'oversized': None,
                    'dedup_status': 'n/a',
                }
            })

        pos = table_end
        prev_end = table_end

    return parents


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)
    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for parent in parent_nodes:
        all_nodes.append(parent)
        # Only token-chunk a genuinely oversized RECOMMENDATION; a short rec keeps its full verbatim
        # text and gets NO lone duplicate child (that lone-child == parent was the 99% duplicate-node
        # defect). The shared topic-prose practice_point is kept WHOLE (one context node per table).
        tc = parent['metadata'].get('token_count')
        if parent['metadata'].get('node_kind') == 'recommendation' and tc and tc > CHUNK_MAX:
            all_nodes.extend(chunk_parent(parent, encoder))
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("ESC standard-table chunking pipeline")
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
