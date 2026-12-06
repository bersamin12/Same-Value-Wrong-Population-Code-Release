"""AHA/ACC standard-table chunking pipeline.

Parses markdown recommendation tables headed by COR/LOE/Recommendations columns
into one parent node per recommendation row and pairs ordinal-matched supportive-text
paragraphs and synopses as child/context nodes.

Usage:
    python -m pipelines.aha_acc_table [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "AHA/ACC"
TEMPLATE = "aha_acc_table"

_TABLE_HEADER_RE = re.compile(r'(?m)^\|.*\bCOR\b.*\|.*\bLOE\b.*\|', re.IGNORECASE)
_TABLE_SEP_RE = re.compile(r'^\|[\s:-]+\|[\s:-]+\|[\s:-]+\|\s*$')
_ROW_ORDINAL_RE = re.compile(r'^(\d+)\.\s+(.*)$', re.DOTALL)


_COR_CELL_RE = re.compile(r'\bcor\b', re.IGNORECASE)
_LOE_CELL_RE = re.compile(r'\bloe\b', re.IGNORECASE)


def _classify_header(header_line: str) -> dict | None:
    """Identify which cell index holds COR / LOE / recommendation text for
    a candidate header row. Handles the modern 3-column format
    (COR | LOE | Recommendations), the older 2011-2014 4-column format
    (<scenario> | COR | LOE | References), and the 5-column NHLBI-mapped
    format used by some 2013 prevention guidelines (Recommendations | NHLBI
    Grade | NHLBI ES | ACC/AHA COR | ACC/AHA LOE) -- matched by a
    word-boundary "cor"/"loe" substring rather than exact cell equality,
    since header cells aren't always the bare word alone."""
    cells = [c.strip().lower() for c in header_line.strip().strip('|').split('|')]
    cor_idx = next((i for i, c in enumerate(cells) if _COR_CELL_RE.search(c)), None)
    loe_idx = next((i for i, c in enumerate(cells) if _LOE_CELL_RE.search(c)), None)
    if cor_idx is None or loe_idx is None:
        return None
    rec_idx = None
    for i, c in enumerate(cells):
        if i in (cor_idx, loe_idx):
            continue
        if c in ('references', 'reference') or 'grade' in c or c in ('es', 'nhlbi es'):
            continue
        rec_idx = i
        break
    if rec_idx is None:
        return None
    return {'cor_idx': cor_idx, 'loe_idx': loe_idx, 'rec_idx': rec_idx, 'ncols': len(cells)}

_SYNOPSIS_HEADING_RE = re.compile(r'(?m)^#{2,6}\s+Synopsis\s*$')
_SUPPORTIVE_TEXT_HEADING_RE = re.compile(
    r'(?m)^#{2,6}\s+Recommendation-Specific\s+Supportive\s+Text\s*$'
)
# Supportive text is searched up to the next REAL SECTION heading (h1-h3) -- NOT the next table.
# AHA groups several COR/LOE tables under one section with continuous rec numbering (recs 1,2 in
# one table, 3 in the next) and ONE shared "Recommendation-Specific Supportive Text" after the
# last table; bounding at the next table would strand the non-final tables' recs without support.
# CRUCIAL: the block-local "Synopsis" / "Recommendation-Specific Supportive Text" headings render at
# h3 in many docs (e.g. 2017 Hypertension, 2018 Cholesterol, 2020 Valvular) -- NOT always h4. A naive
# "next h1-h3 heading" boundary treats those h3 block headings as the next section and truncates the
# window BEFORE the supportive text, so nearly every rec loses its practice_point. The boundary must
# therefore skip any heading whose title is itself Synopsis / Supportive Text, at ANY level.
_SECTION_HEADING_RE = re.compile(r'(?m)^#{1,3}\s+(.+?)\s*$')
_SUPPORTIVE_ITEM_RE = re.compile(r'(?m)^(\d+)\.\s+')
# A supportive block ends where prose ends: the first heading / table row / image / page marker /
# figure-or-table caption after its opening line. Prevents the last block over-capturing the
# sub-heading or paragraph that follows the numbered supportive text.
_SUP_BLOCK_BREAK_RE = re.compile(
    r'(?m)^\s*(?:#{1,6}\s|\||!\[|<!--\s*page|Figure\s+\d|Table\s+\d|Central\s+Illustration)')

# Real document section heading for a recommendation, so section_title carries the actual
# chapter/section (e.g. "5. Shared Decision-Making") rather than the synthesized within-block
# "Recommendation N". We take the nearest preceding Markdown heading, skipping the block-local
# "Synopsis"/"Recommendation-Specific Supportive Text" headings which are not sections.
_HEADING_RE = re.compile(r'(?m)^#{1,6}\s+(.+?)\s*$')
_NON_SECTION_HEADING_RE = re.compile(
    r'^(synopsis|recommendation-specific\s+supportive\s+text)\s*$', re.IGNORECASE)


def _nearest_heading(text: str, pos: int) -> str | None:
    """Text of the last real Markdown heading at or before `pos` (None if none)."""
    last = None
    for m in _HEADING_RE.finditer(text, 0, pos):
        h = m.group(1).strip().lstrip('#').strip()
        if h and not _NON_SECTION_HEADING_RE.match(h):
            last = h
    return last


def _table_caption(text: str, header_start: int) -> str | None:
    """Fallback section label: the table's caption row just above the COR/LOE header
    (e.g. "Recommendations for Shared Decision-Making"), if present."""
    for line in reversed(text[:header_start].splitlines()[-4:]):
        s = line.strip()
        if not s:
            continue
        if s.startswith('|') and not _TABLE_SEP_RE.match(s):
            first = next((c.strip() for c in s.strip('|').split('|') if c.strip()), '')
            if first and 'cor' not in first.lower() and 'loe' not in first.lower():
                return first
        elif not s.startswith('|'):
            break
    return None


def _section_for(text: str, pos: int, header_start: int | None = None) -> str | None:
    """Best real section title for a recommendation at char `pos`: nearest heading,
    else the table caption, else None (caller keeps a synthesized fallback)."""
    return _nearest_heading(text, pos) or (
        _table_caption(text, header_start) if header_start is not None else None)


def _parse_table(text: str, header_start: int) -> tuple[list[dict], int]:
    """Parse one COR/LOE table starting at `header_start`. Returns
    (rows, end_pos) where rows is a list of {ordinal, cor_raw, loe_raw, text}
    (ordinal is None if the row has no explicit leading number -- true for
    the older 4-column format, where the caller synthesizes a positional
    id) and end_pos is the character offset just past the table."""
    lines = text[header_start:].splitlines(keepends=True)
    header_cols = _classify_header(lines[0]) if lines else None
    if header_cols is None:
        return [], header_start + (len(lines[0]) if lines else 0)

    consumed = len(lines[0]) + (len(lines[1]) if len(lines) > 1 else 0)  # header + separator row
    i = 2
    rows = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped.startswith('|'):
            break
        cells = [c.strip() for c in stripped.strip('|').split('|')]
        if len(cells) >= header_cols['ncols']:
            cor_raw = cells[header_cols['cor_idx']]
            loe_raw = cells[header_cols['loe_idx']]
            rec_text = cells[header_cols['rec_idx']]
            # Category-header rows baked into the table (e.g. a "Goals for
            # Optimization..." sub-heading row) repeat identical text in
            # all 3 cells -- skip them, they're not recommendations. This
            # is distinct from genuine "Value Statement" rows, which also
            # repeat the same text across the COR/LOE cells but have a
            # real recommendation sentence in the Recommendations cell.
            if cor_raw == loe_raw == rec_text.strip():
                consumed += len(line)
                i += 1
                continue
            m = _ROW_ORDINAL_RE.match(rec_text)
            ordinal = m.group(1) if m else None
            rows.append({'ordinal': ordinal, 'cor_raw': cor_raw, 'loe_raw': loe_raw, 'text': rec_text})
        consumed += len(line)
        i += 1
    return rows, header_start + consumed


def _trim_block(block: str) -> str:
    """Cut a supportive block at the first structural break after its opening line, so it holds
    only the numbered supportive paragraph -- never the sub-heading / figure / page marker below."""
    m = _SUP_BLOCK_BREAK_RE.search(block, 1)   # skip pos 0 (the block's own "N. ..." start)
    return (block[:m.start()] if m else block).strip()


def _extract_supportive_text_blocks(text: str) -> dict[str, str]:
    """Split recommendation-specific support into one prose block per ordinal.

    Keep the run numbered 1, 2, 3, and so on. Stop on an out-of-sequence
    number so later captions, references, and headings stay outside the blocks.
    """
    blocks: dict[str, str] = {}
    matches = list(_SUPPORTIVE_ITEM_RE.finditer(text))
    prev = 0
    for idx, m in enumerate(matches):
        ordv = int(m.group(1))
        if ordv != prev + 1:          # sequence broke -> everything after is not supportive text
            break
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        blocks[m.group(1)] = _trim_block(text[start:end])
        prev = ordv
    return blocks


def _next_real_section(text: str, start: int) -> int:
    """Find the next h1, h2, or h3 section offset, or return len(text).

    Skip block-local Synopsis and Recommendation-Specific Supportive Text headings.
    """
    for m in _SECTION_HEADING_RE.finditer(text, start):
        title = m.group(1).strip().lstrip('#').strip()
        if not _NON_SECTION_HEADING_RE.match(title):
            return m.start()
    return len(text)


def _find_table_context(text: str, table_end: int) -> tuple[str, dict[str, str]]:
    """Find the synopsis and ordinal support blocks before the next section.

    The search can cross other tables when several tables share one support
    section. Return (synopsis_text, {ordinal: block}).
    """
    region_end = _next_real_section(text, table_end)
    region = text[table_end:region_end]

    synopsis_text = ""
    syn_match = _SYNOPSIS_HEADING_RE.search(region)
    sup_match = _SUPPORTIVE_TEXT_HEADING_RE.search(region)
    if syn_match:
        syn_end = sup_match.start() if sup_match else len(region)
        synopsis_text = region[syn_match.end():syn_end].strip()

    supportive_blocks: dict[str, str] = {}
    if sup_match:
        supportive_blocks = _extract_supportive_text_blocks(region[sup_match.end():])

    return synopsis_text, supportive_blocks


# --- Narrative Class-heading fallback (a handful of older AHA/ACC docs,
# e.g. "2011 Carotid Vertebral Artery", state recommendations as numbered
# list items grouped under "##### Class I" / "##### Class IIa" / etc.
# headings instead of COR/LOE table rows, each item ending in an inline
# "(Level of Evidence: C)" tag). Only used when a document has no COR/LOE
# tables at all -- documents with tables are assumed to already carry their
# recommendations there, so this never double-extracts alongside table rows.
_NARRATIVE_CLASS_HEADING_RE = re.compile(
    r'(?im)^#{1,6}\s+Class\s+(I|IIa|IIb|III)\s*(?::\s*(.+))?\s*$'
)
_NARRATIVE_ITEM_START_RE = re.compile(r'(?m)^(\d+)\.\s+')
_ANY_HEADING_RE = re.compile(r'(?m)^#{1,6}\s+\S')
_LOE_TAG_RE = re.compile(r'\(Level of Evidence:\s*([A-C](?:-[A-Z])?)\)', re.IGNORECASE)


def _build_narrative_class_parents(text: str, filename: str) -> list[dict]:
    parents = []
    for m in _NARRATIVE_CLASS_HEADING_RE.finditer(text):
        roman, suffix = m.group(1), m.group(2)
        cor = roman if not suffix else f"{roman}: {suffix.strip()}"
        # real section = nearest heading above the Class heading (fallback: the Class label)
        section = _nearest_heading(text, m.start()) or f"Class {roman} Recommendation"

        next_heading = _ANY_HEADING_RE.search(text, m.end())
        region_end = next_heading.start() if next_heading else len(text)
        region = text[m.end():region_end]

        item_starts = list(_NARRATIVE_ITEM_START_RE.finditer(region))
        for item_m in item_starts:
            loe_match = _LOE_TAG_RE.search(region, item_m.end(), item_m.end() + 2000)
            if not loe_match:
                continue  # not a graded recommendation statement -- skip
            item_text = region[item_m.start():loe_match.end()].strip()
            ordinal = item_m.group(1)
            rec_number = f"{roman}-{ordinal}"

            parents.append({
                'node_id': str(uuid.uuid4()),
                'node_type': 'parent',
                'text': item_text,
                'metadata': {
                    'source_document': filename,
                    'organization': ORGANIZATION,
                    'template': TEMPLATE,
                    'section_title': section,
                    'rec_number': rec_number,
                    'node_kind': 'recommendation',
                    'class_of_recommendation': cor,
                    'evidence_grade': loe_match.group(1),
                    'grade_raw': f"Class {cor} / {loe_match.group(0)}",
                    'grading_system': 'ACC_AHA_COR_LOE',
                    'char_count': len(item_text),
                    'token_count': None,
                    'parent_id': None,
                    'chunk_index': None,
                    'oversized': None,
                    'dedup_status': 'n/a',
                }
            })
    return parents


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    parents = []
    pos = 0
    table_index = 0
    while True:
        header_match = _TABLE_HEADER_RE.search(text, pos)
        if not header_match:
            break
        table_index += 1
        rows, table_end = _parse_table(text, header_match.start())
        if not rows:
            pos = table_end
            continue
        synopsis_text, supportive_blocks = _find_table_context(text, table_end)
        # real section heading for every rec in this table (fallback: table caption)
        section = _section_for(text, header_match.start(), header_match.start()) \
            or f"Table {table_index}"

        # supportive text is now SECTION-wide (shared across grouped tables), so more supportive
        # entries than this table's rows is expected. Only warn on genuine UNDER-supply: a rec
        # ordinal in this table that has no matching supportive block.
        row_ords = [r['ordinal'] for r in rows if r['ordinal']]
        missing = [o for o in row_ords if o not in supportive_blocks]
        if supportive_blocks and missing:
            print(f"    NOTE: {filename}: table at char {header_match.start()} rec ordinal(s) "
                  f"{missing} have no supportive-text match")

        for row_pos, row in enumerate(rows, start=1):
            # Older 4-column tables have no leading "N. " ordinal in the
            # recommendation cell -- synthesize a positional id so the node
            # still has a stable, traceable rec_number.
            ordinal = row['ordinal']
            rec_number = ordinal if ordinal else f"T{table_index}-{row_pos}"

            cor = grading.normalize_aha_acc_cor(row['cor_raw'])
            loe = row['loe_raw'] or None
            # The recommendation node carries ONLY the statement. Its one
            # "Recommendation-Specific Supportive Text" paragraph (matched by the rec's ordinal
            # older no-ordinal tables fall back to row position) is emitted as a single
            # practice_point node in process_file -- never concatenated (that produced the
            # duplicate/noisy children). Synopsis is intentionally NOT emitted (it is shared
            # table context, not a per-recommendation practice point).
            statement = row['text']

            node_id = str(uuid.uuid4())
            parents.append({
                'node_id': node_id,
                'node_type': 'parent',
                'text': statement,
                # carried for process_file; stripped before export (private, leading underscore)
                '_supportive': supportive_blocks.get(ordinal or str(row_pos)),
                'metadata': {
                    'source_document': filename,
                    'organization': ORGANIZATION,
                    'template': TEMPLATE,
                    'section_title': section,
                    'rec_number': rec_number,
                    'node_kind': 'recommendation',
                    'class_of_recommendation': cor,
                    'evidence_grade': loe,
                    'grade_raw': f"COR {row['cor_raw']} / LOE {row['loe_raw']}",
                    'grading_system': 'ACC_AHA_COR_LOE',
                    'char_count': len(statement),
                    'token_count': None,
                    'parent_id': None,
                    'chunk_index': None,
                    'oversized': None,
                    'dedup_status': 'n/a',
                }
            })

        pos = table_end

    if not parents:
        parents = _build_narrative_class_parents(text, filename)

    return parents


def _make_support_node(parent: dict, text: str, encoder) -> dict:
    """A practice_point node carrying supportive text / synopsis for a recommendation,
    linked to it by parent_id and inheriting its section_title + rec_number."""
    pm = parent['metadata']
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'child',
        'text': text,
        'metadata': {
            'source_document': pm['source_document'],
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': pm['section_title'],
            'rec_number': pm['rec_number'],
            'node_kind': 'practice_point',
            'class_of_recommendation': None,
            'evidence_grade': None,
            'grade_raw': None,
            'grading_system': None,
            'char_count': len(text),
            'token_count': tokens.count_tokens(text, encoder),
            'parent_id': parent['node_id'],
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)
    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for parent in parent_nodes:
        supportive = parent.pop('_supportive', None)   # strip private field before export

        # the recommendation, then its one supportive-text practice_point (verbatim from source)
        base_nodes = [parent]
        if supportive:
            base_nodes.append(_make_support_node(parent, supportive, encoder))

        # Only token-chunk a node that is genuinely oversized; a short node keeps its
        # full verbatim text and gets NO lone duplicate child (the old defect).
        for base in base_nodes:
            all_nodes.append(base)
            tc = base['metadata'].get('token_count')
            if tc and tc > CHUNK_MAX:
                all_nodes.extend(chunk_parent(base, encoder))
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("AHA/ACC standard-table chunking pipeline")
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
