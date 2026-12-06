"""Share table, grading, and node helpers across the older AHA/ACC parsers.

aha_acc_table.py handles the modern modular tables, plus two older
documents with layouts it can already parse. aha_nhlbi, aha_supportive,
and aha_narrative handle the other 2011 to 2017 layouts. These helpers
provide the COR/LOE scanner, footnote-aware grading, 16-field node
builders, and the process_file and main entry points.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "AHA/ACC"
GRADING_SYSTEM = "ACC_AHA_COR_LOE"

# A table is a recommendation table iff its header row names both COR and LOE.
TABLE_HEADER_RE = re.compile(r'(?m)^\|.*\bCOR\b.*\|.*\bLOE\b.*\|', re.IGNORECASE)
_COR_CELL_RE = re.compile(r'\bcor\b', re.IGNORECASE)
_LOE_CELL_RE = re.compile(r'\bloe\b', re.IGNORECASE)
# Ordinal at the start of a recommendation cell: "1.", "2.", "3a.", "1b." ...
ORDINAL_RE = re.compile(r'^(\d+[a-z]?)\.\s+', re.IGNORECASE)
_HEADING_RE = re.compile(r'(?m)^#{1,6}\s+(.+?)\s*$')
_SEP_ROW_RE = re.compile(r'^\|[\s:|-]+$')

# Footnote / superscript-reference debris that clings to COR & LOE cells:
#   daggers "IIb†", "III: No Benefit†", "IIa‡", "IIa§", trailing "*",
#   and pure-superscript math spans "$ ^{{229}} $".
_DAGGER_RE = re.compile(r'[†‡§¶‖]')
_TRAIL_STAR_RE = re.compile(r'\*+\s*$')
_SUPERSCRIPT_SPAN_RE = re.compile(r'\$\s*\^?\{+[^}]*\}+\s*\$')
# Values that are not a grade at all -> None.
_NULLISH = {"", "—", "–", "-", "n/a", "na", "none", "…", "..."}
VALID_COR_RE = re.compile(r'^(I|IIa|IIb|III)(\s*:\s*(Harm|No Benefit))?$', re.IGNORECASE)


# ─────────────────────────── cell / grade helpers ──────────────────────────

def split_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip('|').split('|')]


def strip_footnotes(s: str | None) -> str:
    """Remove dagger glyphs, trailing stars and pure-superscript math spans
    from a COR cell, leaving the class token / qualifier intact."""
    if not s:
        return ""
    s = _SUPERSCRIPT_SPAN_RE.sub("", s)
    s = _DAGGER_RE.sub("", s)
    s = _TRAIL_STAR_RE.sub("", s)
    return s.strip()


def normalize_cor(raw: str | None) -> str | None:
    """Footnote-tolerant COR normalization: strip daggers/superscripts, map
    em-dash / blank / n/a -> None, then defer to the shared class map."""
    stripped = strip_footnotes(raw)
    if stripped.lower() in _NULLISH:
        return None
    return grading.normalize_aha_acc_cor(stripped)


def is_valid_cor(raw: str | None) -> bool:
    """True iff the (footnote-stripped) cell is a recognizable COR token.
    Used to tell a real recommendation row from a supportive/prose row."""
    return bool(VALID_COR_RE.match(strip_footnotes(raw)))


def clean_loe(raw: str | None) -> str | None:
    """Extract the LOE letter grade, dropping superscript references but
    KEEPING real qualifiers like 'C (up to 1 y)' or 'B-R' / 'B-NR'."""
    if not raw:
        return None
    s = _SUPERSCRIPT_SPAN_RE.sub("", raw)
    s = re.sub(r'\^?\{+[^}]*\}+', "", s)      # bare superscript braces w/o $...$
    s = _DAGGER_RE.sub("", s).replace("$", "").strip()
    if s.lower() in _NULLISH:
        return None
    return s or None


# ─────────────────────────── table scanning ────────────────────────────────

def classify_header(header_cells: list[str]) -> dict | None:
    """Locate the COR / LOE / recommendation-text columns in a header row.
    Mirrors aha_acc_table._classify_header: COR/LOE by word-boundary match,
    rec = first remaining cell that is not a references / grade / evidence
    column. Returns {cor_idx, loe_idx, rec_idx, ncols} or None."""
    cells = [c.strip().lower() for c in header_cells]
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


def find_column(header_cells: list[str], keyword: str) -> int | None:
    """Index of the first header cell containing `keyword` (case-insensitive)."""
    kw = keyword.lower()
    return next((i for i, c in enumerate(header_cells) if kw in c.strip().lower()), None)


def iter_tables(text: str):
    """Yield (header_start, header_cells, data_rows) for every COR/LOE table.
    `data_rows` is the list of raw cell-lists after the header+separator row,
    up to the first non-pipe line. Family modules interpret the rows."""
    pos = 0
    while True:
        m = TABLE_HEADER_RE.search(text, pos)
        if not m:
            break
        lines = text[m.start():].splitlines(keepends=True)
        header_cells = split_cells(lines[0])
        consumed = len(lines[0])
        data_rows = []
        i = 1
        # skip a leading separator row if present
        if i < len(lines) and _SEP_ROW_RE.match(lines[i].strip()):
            consumed += len(lines[i])
            i += 1
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped.startswith('|'):
                break
            consumed += len(lines[i])
            i += 1
            if _SEP_ROW_RE.match(stripped):
                continue
            data_rows.append(split_cells(stripped))
        yield m.start(), header_cells, data_rows
        pos = m.start() + consumed


def nearest_heading(text: str, pos: int) -> str | None:
    last = None
    for m in _HEADING_RE.finditer(text, 0, pos):
        h = m.group(1).strip().lstrip('#').strip()
        if h:
            last = h
    return last


def table_caption(text: str, header_start: int) -> str | None:
    """The caption row directly above a table header (first non-COR/LOE cell)."""
    for line in reversed(text[:header_start].splitlines()[-4:]):
        s = line.strip()
        if not s:
            continue
        if s.startswith('|') and not _SEP_ROW_RE.match(s):
            first = next((c for c in split_cells(s) if c), '')
            if first and 'cor' not in first.lower() and 'loe' not in first.lower():
                return first
        elif not s.startswith('|'):
            break
    return None


def section_for(text: str, header_start: int) -> str | None:
    return nearest_heading(text, header_start) or table_caption(text, header_start)


# ─────────────────────────── node builders ─────────────────────────────────

def make_rec_node(filename: str, template: str, *, section: str | None, rec_number: str,
                  text: str, cor: str | None, loe: str | None, grade_raw: str) -> dict:
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': text,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': template,
            'section_title': section,
            'rec_number': rec_number,
            'node_kind': 'recommendation',
            'class_of_recommendation': cor,
            'evidence_grade': loe,
            'grade_raw': grade_raw,
            'grading_system': GRADING_SYSTEM,
            'char_count': len(text),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


def make_support_node(parent: dict, text: str, encoder, template: str) -> dict:
    """A practice_point carrying supportive/rationale text, linked to its
    recommendation by parent_id and inheriting its section_title + rec_number."""
    pm = parent['metadata']
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'child',
        'text': text,
        'metadata': {
            'source_document': pm['source_document'],
            'organization': ORGANIZATION,
            'template': template,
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


# ─────────────────── prose / practice_point helpers ────────────────────────
# Section-level supportive prose -> practice_point nodes (ESC-style), shared by the
# narrative extractor's two branches. Ported from esc._clean_prose / _topic_sections.

_PP_HEADING_RE = re.compile(r'(?m)^(#{1,6})\s+(.+?)\s*$')
_PAGE_COMMENT_RE = re.compile(r'^<!--\s*page\s+\d+\s*-->', re.IGNORECASE)
_CHAPTER_HEADING_RE = re.compile(r'(?m)^#{1,2}\s+\d')            # "# N ..." / "## N ..."
# a numbered item (recommendation head or its page-break-split fragment)
_NUM_ITEM_RE = re.compile(r'^\d+[a-z]?\.\s')
# figure / table / cross-reference / citation scaffolding lines
_DROP_LINE_RE = re.compile(
    r'^(?:FIGURE\b|TABLE\b|NON-TEXT:|See\s+(?:Table|Figure|Section|Online\s+Data)'
    r'|Modified\s+with\s+permission|Reprinted|Adapted\s+from|Reproduced'
    r'|https?://|www\.)', re.IGNORECASE)
_GLOSSARY_RE = re.compile(r'^[A-Z][A-Za-z0-9/()-]{0,7}\s+indicates\b')  # abbrev glossary
_LEAD_SUPER_RE = re.compile(r'^\$\s*\^')                          # "$ ^{229} $ ..." footnote
_FENCE_RE = re.compile(r'(?s)```.*?```')                          # mermaid / code fences
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')                     # ![](imgs/...) image tags


def clean_prose(block: str) -> str:
    """Keep the substantive supportive-prose paragraphs of a text block; drop table
    rows, headings, bullet/checklist lines, image tags, page markers, mermaid/code
    fences, figure/citation scaffolding, the abbreviation glossary, footnote spans, and
    any recommendation text (numbered-item heads, page-break fragments carrying a
    '(Level of Evidence:...)' tag) so rec text is never duplicated into a practice_point."""
    block = _FENCE_RE.sub("", _IMG_RE.sub("", block))
    keep = []
    for para in re.split(r'\n\s*\n', block):
        p = " ".join(para.split())
        if not p or p[0] in '|#*!•-$':                    # table/heading/emphasis/image/bullet/math
            continue
        if _PAGE_COMMENT_RE.match(p) or _LEAD_SUPER_RE.match(p):
            continue
        if _DROP_LINE_RE.match(p) or _GLOSSARY_RE.match(p):
            continue
        if _NUM_ITEM_RE.match(p) or 'Level of Evidence' in p:   # rec head / page-break tail
            continue
        if len(p) < 40:
            continue
        if '.' not in p and len(p) < 120:                 # period-less short label -> checklist fragment
            continue
        keep.append(p)
    return "\n\n".join(keep).strip()


def topic_sections(text: str, start: int, end: int) -> list[tuple[str | None, str, int]]:
    """Split region [start,end) at its natural sub-headings into (heading, prose,
    abs_start) segments in document order. Leading prose before the first heading gets
    heading=None. Empty (all-scaffolding) segments are dropped. abs_start is the source
    offset of the segment body (for document-order sorting)."""
    region = text[start:end]
    heads = list(_PP_HEADING_RE.finditer(region))
    segs: list[tuple[str | None, int, int]] = []
    if not heads or heads[0].start() > 0:
        segs.append((None, 0, heads[0].start() if heads else len(region)))
    for i, h in enumerate(heads):
        body_end = heads[i + 1].start() if i + 1 < len(heads) else len(region)
        segs.append((h.group(2).strip(), h.end(), body_end))
    out: list[tuple[str | None, str, int]] = []
    for heading, bs, be in segs:
        prose = clean_prose(region[bs:be])
        if prose:
            out.append((heading, prose, start + bs))
    return out


def chapter_start(text: str, pos: int) -> int:
    """Offset of the nearest numbered h1/h2 chapter heading at or before pos (0 if none)."""
    last = 0
    for m in _CHAPTER_HEADING_RE.finditer(text, 0, pos):
        last = m.start()
    return last


def make_pp_node(filename: str, template: str, *, section: str | None,
                 rec_number: str, text: str, evidence_grade: str | None = None,
                 grade_raw: str | None = None, grading_system: str | None = None) -> dict:
    """A section-level practice_point (ESC-style): a parent node with parent_id=None,
    sharing its section's section_title. The explorer renders it adjacent to that
    section's recommendations in document order.

    Grade fields default to null (grade-less context, the usual case). A caller may pass
    evidence_grade / grade_raw / grading_system to carry a genuine quality grade -- e.g.
    an NHLBI Evidence Statement whose 'Strength of Evidence' is High/Moderate/Low."""
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': text,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': template,
            'section_title': section,
            'rec_number': rec_number,
            'node_kind': 'practice_point',
            'class_of_recommendation': None,
            'evidence_grade': evidence_grade,
            'grade_raw': grade_raw,
            'grading_system': grading_system,
            'char_count': len(text),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


# ─────────────────────────── runner contract ───────────────────────────────

def process_file(path: Path, encoder, template: str, build_parent_nodes) -> list[dict]:
    """Standard emit: token-count each rec, then rec -> its one supportive
    practice_point (if any) -> chunk only if genuinely oversized. Mirrors
    aha_acc_table.process_file so structure matches the rest of the corpus."""
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)
    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for parent in parent_nodes:
        supportive = parent.pop('_supportive', None)
        base_nodes = [parent]
        if supportive:
            base_nodes.append(make_support_node(parent, supportive, encoder, template))
        for base in base_nodes:
            all_nodes.append(base)
            tc = base['metadata'].get('token_count')
            if tc and tc > CHUNK_MAX:
                all_nodes.extend(chunk_parent(base, encoder))
    return all_nodes


def run_main(description: str, template: str, build_parent_nodes) -> None:
    parser = io_utils.build_arg_parser(description)
    args = parser.parse_args()
    manifest_df = io_utils.load_manifest(args.manifest)
    files = io_utils.discover_files(manifest_df, template, io_utils.CORPUS_ROOT, args.files, args.limit)
    encoder = tokens.get_encoder()
    print(f"Processing {len(files)} {template} files...")
    for path in files:
        nodes = process_file(path, encoder, template, build_parent_nodes)
        if args.dry_run:
            io_utils.print_dry_run_summary(path, nodes)
        else:
            out_path = io_utils.export_nodes(nodes, path, args.out_dir)
            print(f"  {path.name} -> {out_path.name} ({len(nodes)} nodes)")
