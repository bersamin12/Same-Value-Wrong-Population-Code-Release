"""ASN Kidney Health Guidance (ASN_KHG) chunking pipeline.

Extracts practice-point tables and structured guidance statements as atomic nodes
alongside section-level narrative context.

Usage:
    python -m pipelines.asn_khg [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.section_split import split_by_heading

ORGANIZATION = "ASN_KHG"
TEMPLATE = "asn_khg"

# ── noise / prose helpers ────────────────────────────────────────────────────
_CODEFENCE_RE = re.compile(r'```.*?```', re.DOTALL)          # incl. ```mermaid
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')
_PAGE_COMMENT_RE = re.compile(r'^<!--\s*page\s+\d+\s*-->$', re.IGNORECASE)
# A footnote/abbreviation line: "$ ^{a} $..." marker, or "ABBR, lower-case gloss".
_FOOTNOTE_START_RE = re.compile(r'^(?:\$\s*\^|[A-Z][A-Za-z0-9-]{1,7},\s+[a-z(])')
_FIGCAP_RE = re.compile(
    r'^(Figure|Table|Central\s+Illustration|Supplementary|Box)\s+\S+\s*[|.:]', re.IGNORECASE)


def _strip_noise(s: str) -> str:
    s = _CODEFENCE_RE.sub(' ', s)
    s = _NONTEXT_RE.sub('', s)
    s = _IMG_RE.sub('', s)
    s = _PAGE_RE.sub('', s)
    return s


def _clean_prose(block: str) -> str:
    """Keep substantive prose paragraphs: drop code/figures/page markers, table
    rows (|-lines), headings, footnote/abbreviation lines and short captions."""
    keep = []
    for para in re.split(r'\n\s*\n', _strip_noise(block)):
        p = " ".join(para.split())
        if not p or p.startswith('|') or p.startswith('#'):
            continue
        if _PAGE_COMMENT_RE.match(p) or _FOOTNOTE_START_RE.match(p) or _FIGCAP_RE.match(p):
            continue
        if len(p) >= 40:
            keep.append(p)
    return "\n\n".join(keep).strip()


# ── front / back matter to drop from the prose pass ──────────────────────────
# Each markdown heading is its own section (split_by_heading), so this drops only
# the title-echo / abstract / methods / references paragraphs -- the substantive
# guidance sub-sections keep their own headings and survive.
_DROP_TITLE_RE = re.compile(
    r'^(?:ASN\s+Kidney\s+Health\s+Guidance\b|Abstract\b|Introduction\b|Methodolog|Methods?\b'
    r'|Key\s+Points\b|References?\b|Disclosures?\b|Acknowledge?ments?\b|Conflicts?\b'
    r'|Funding\b|Supplementary\b|Author\b)', re.IGNORECASE)


def _drop_section(title: str, node_kind: str) -> bool:
    if node_kind in ('front_matter', 'appendix'):
        return True
    return bool(_DROP_TITLE_RE.match((title or "").strip()))


# ── table detection ──────────────────────────────────────────────────────────
def _is_separator_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith('|'):
        return False
    cells = stripped.strip('|').split('|')
    return bool(cells) and all(re.fullmatch(r'[\s:-]+', c) for c in cells)


def _split_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip('|').split('|')]


def _find_tables(text: str) -> list[dict]:
    """Locate every markdown table (a |-header row followed by a |---| separator).
    Returns dicts {start, end, header, rows} with char offsets; header/rows are
    lists of stripped cell strings (data rows only)."""
    lines = text.splitlines(keepends=True)
    offs, off = [], 0
    for ln in lines:
        offs.append(off)
        off += len(ln)

    tables: list[dict] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if line.strip().startswith('|') and i + 1 < n and _is_separator_row(lines[i + 1]):
            header = _split_cells(line)
            start = offs[i]
            j = i + 2
            rows = []
            while j < n and lines[j].strip().startswith('|'):
                if not _is_separator_row(lines[j]):
                    rows.append(_split_cells(lines[j]))
                j += 1
            end = offs[j] if j < n else len(text)
            tables.append({'start': start, 'end': end, 'header': header, 'rows': rows})
            i = j
        else:
            i += 1
    return tables


# ── captions / section titles for tables ─────────────────────────────────────
_CAPTION_RE = re.compile(r'^(?:#{1,6}\s*)?((?:Table|Box)\s+\d+\b.*)$', re.IGNORECASE)
_ANY_HEADING_RE = re.compile(r'(?m)^#{1,6}\s+(.+?)\s*$')


def _table_caption(text: str, start: int) -> str | None:
    """A 'Table N ...' / 'Box N ...' caption within the few non-blank lines above
    the table header, if present."""
    seen = 0
    for line in reversed(text[:start].splitlines()):
        s = line.strip()
        if not s or _PAGE_COMMENT_RE.match(s) or s.startswith('|'):
            continue
        m = _CAPTION_RE.match(s.lstrip('#').strip())
        if m:
            return m.group(1).strip()
        seen += 1
        if seen >= 3:
            break
    return None


def _nearest_heading(text: str, pos: int) -> str | None:
    last = None
    for m in _ANY_HEADING_RE.finditer(text, 0, pos):
        last = m.group(1).strip()
    return last


def _table_section(text: str, start: int) -> str:
    return _table_caption(text, start) or _nearest_heading(text, start) or "Guidance"


def _clean_header(cell: str) -> str:
    return re.sub(r'[^a-z]', '', cell.lower())


# ── node builder ─────────────────────────────────────────────────────────────
def _pp(text: str, filename: str, section_title: str | None, rec_number: str | None,
        offset: int) -> dict:
    """One ungraded, parent-level practice_point. `offset` (source position) is
    kept under '_off' only for document-order sorting and popped before export."""
    node_text = _strip_noise(text).strip()
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': node_text,
        '_off': offset,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': section_title,
            'rec_number': rec_number,
            'node_kind': 'practice_point',
            'class_of_recommendation': None,
            'evidence_grade': None,
            'grade_raw': None,
            'grading_system': None,
            'char_count': len(node_text),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


# ── table classifiers / emitters ─────────────────────────────────────────────
_TIER_RE = re.compile(r'^(Basic|Advanced|Intensive)\b', re.IGNORECASE)
# a top-level "N. " item boundary (period followed by whitespace); guards against
# decimals like "1.2" (no space after the dot) and sub-items "a."/"b.".
_ITEM_RE = re.compile(r'(?<![\d.])(\d{1,2})\.\s')


def _is_footnote_row(cells: list[str]) -> bool:
    nonempty = [c for c in cells if c]
    if not nonempty:
        return True
    if all(c.startswith('$') for c in nonempty):
        return True
    return len(nonempty) > 1 and len(set(nonempty)) == 1     # every cell identical


def _emit_tiered(text: str, t: dict, filename: str) -> list[dict]:
    """Header 'Strategy | Description | Rationale' with Basic/Advanced/Intensive
    tier-header rows -> one practice_point per strategy row (tier in section_title)."""
    base = _table_section(text, t['start'])
    tier = None
    out = []
    for cells in t['rows']:
        first = cells[0] if cells else ""
        rest = cells[1:]
        if _TIER_RE.match(first) and not any(c for c in rest):
            tier = re.sub(r'[^A-Za-z].*$', '', first).strip()      # "Basic"/"Advanced"/"Intensive"
            continue
        if _is_footnote_row(cells):
            continue
        parts = [c for c in cells if c]
        if not parts or not first:
            continue
        text = "\n\n".join(parts)                                  # verbatim source order, no injected words
        section = f"{base} — {tier}" if tier else base
        out.append(_pp(text, filename, section, None, t['start']))
    return out


def _numbered_col(header: list[str]) -> int | None:
    for i, h in enumerate(header):
        if 'practicepoint' in _clean_header(h):
            return i
    return None


def _emit_numbered(text: str, t: dict, filename: str, col: int) -> list[dict]:
    """A practice-points column cramming 1..N numbered items -> one practice_point
    each. Cells not starting with a top-level ordinal (e.g. the abbreviations
    glossary) are skipped; only the monotonically increasing 1,2,3,... run is kept."""
    section = _table_section(text, t['start'])
    buf_parts = []
    for cells in t['rows']:
        if col < len(cells) and re.match(r'^\s*\d{1,2}\.\s', cells[col]):
            buf_parts.append(cells[col])
    buf = " ".join(buf_parts)

    bounds = []                                # (offset_in_buf, item_number) for the clean 1..N run
    expected = 1
    for m in _ITEM_RE.finditer(buf):
        if int(m.group(1)) == expected:
            bounds.append((m.start(), expected))
            expected += 1
    out = []
    for k, (pos, num) in enumerate(bounds):
        seg_end = bounds[k + 1][0] if k + 1 < len(bounds) else len(buf)
        item = buf[pos:seg_end].strip()
        if item:
            out.append(_pp(item, filename, section, str(num), t['start']))
    return out


def _emit_reference(text: str, t: dict, filename: str) -> list[dict]:
    """A reference/framework/drug table kept WHOLE as one context practice_point."""
    section = _table_section(text, t['start'])
    block = text[t['start']:t['end']]
    text = _strip_noise(block).strip()
    if not text:
        return []
    return [_pp(text, filename, section, None, t['start'])]


def _emit_table(text: str, t: dict, filename: str) -> list[dict]:
    cleaned = [_clean_header(h) for h in t['header']]
    if any('strateg' in c for c in cleaned):
        rows = _emit_tiered(text, t, filename)
        if rows:
            return rows
    col = _numbered_col(t['header'])
    if col is not None:
        rows = _emit_numbered(text, t, filename, col)
        if rows:
            return rows
    return _emit_reference(text, t, filename)


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    nodes: list[dict] = []

    # 1) tables (global scan) -> exploded / whole practice_points
    for t in _find_tables(text):
        nodes.extend(_emit_table(text, t, filename))

    # 2) guidance prose -> one practice_point per kept heading section (table rows
    #    are |-lines and are dropped by _clean_prose, so no double-counting)
    for section in split_by_heading(text):
        if _drop_section(section['title'], section['node_kind']):
            continue
        prose = _clean_prose(text[section['start']:section['end']])
        if prose:
            nodes.append(_pp(prose, filename, section['title'], None, section['start']))

    nodes.sort(key=lambda n: n['_off'])          # document order for the explorer
    for n in nodes:
        n.pop('_off', None)
    return nodes


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    nodes = build_parent_nodes(raw_text, path.name)
    # Every node is a section-level practice_point (context), kept WHOLE and never
    # token-chunked -- exactly as esc.py treats its topic-context nodes. Chunking a
    # practice_point here only produced a lone child == parent (the duplicate-node
    # defect); grounding/explorer don't need chunking, so we skip it entirely.
    for n in nodes:
        n['metadata']['token_count'] = tokens.count_tokens(n['text'], encoder)
    return nodes


def main():
    parser = io_utils.build_arg_parser("ASN Kidney Health Guidance chunking pipeline")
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
