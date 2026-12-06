"""ATTD International Consensus on Time in Range chunking pipeline.

Extracts structured target tables and consensus guidance statements into atomic
recommendation units with shared section metadata.

Usage:
    python -m pipelines.attd [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ATTD"
TEMPLATE = "attd"
GRADING_SYSTEM = "ATTD_consensus"
EVIDENCE_LIMITED = "ATTD_limited"    # this org's own tier, not a shared scale -- see ish.py/espe.py

HEADING_MAX_CHARS = 70          # a heading that lost its '#' markers is short; body prose is not


# ── float map ───────────────────────────────────────────────────────────────
# (label, start anchor, end anchor, in-prose citation). Anchors are matched with
# re.match against a whole line and must each resolve to EXACTLY ONE line --
# Table 1's start needs its trailing '|$' or it also matches Table 2's first row.
# Floats with citation None are furniture: excised, never emitted.
_FLOAT_MAP = (
    ('Table 1',  r'\| 1\. Number of days CGM worn \|$',
                 r'\| CV, coefficient of variation; LBGI',                           '(Table 1)'),
    ('Table 2',  r'\| Table 2—Standardized CGM metrics',
                 r'\| CV, coefficient of variation\. .*sulfonylureas',               '(Table 2)'),
    ('Table 3',  r'Table 3—Guidance on targets',
                 r'Each incremental 5% increase in TIR .*type 1 or type 2 diabetes', '(Table 3)'),
    ('Table 4',  r'Table 4—Guidance on targets',
                 r'Each incremental 5% increase in TIR .*pregnancy',                 '(Table 4)'),
    ('Figure 1', r'\*BEDROCK_CAPTION: Type 1a',
                 r'Figure 1—',                                                       None),
    ('Table 5',  r'Table 5—Estimate of A1C',
                 r'The difference between findings from the two studies',            '(Table 5)'),
    ('Figure 2', r'### AGP Report',
                 r'Figure 2—',                                                       None),
)

_BODY_END_RE = re.compile(r'Funding and Duality of Interest\.')
_NOISE_RE = re.compile(r'\s*(?:<!--|!\[|```|NON-TEXT:|\*BEDROCK)')
_TERM_RE = re.compile(r'[.!?:”")\]]\s*$')
_SEP_CELL_RE = re.compile(r'[\s:-]+$')

_LIMITED_RE = re.compile(r'\\S\b')                     # LaTeX section symbol in a group cell
_FOOTNOTE_SECTION_RE = re.compile(r'§[^§]*$')          # the '§...' sentence of a table footnote

# Tables 2, 3 and 4 carry the consensus targets and become recommendations. Table 1
# is the superseded 2017 metric list and Table 5 is a lookup of study estimates --
# reference material, not guidance, so both stay context.
_TARGET_TABLES = ('Table 2', 'Table 3', 'Table 4')


def _resolve(lines: list[str], pattern: str) -> int:
    hits = [i for i, line in enumerate(lines) if re.match(pattern, line)]
    if len(hits) != 1:
        raise ValueError(f"float anchor {pattern!r} matched {len(hits)} lines, expected exactly 1")
    return hits[0]


def _validate_map(lines: list[str]) -> dict[str, tuple[int, int]]:
    """Resolve every anchor pair and assert the regions are disjoint and ascending."""
    regions = {}
    for label, start_pat, end_pat, _ in _FLOAT_MAP:
        start, end = _resolve(lines, start_pat), _resolve(lines, end_pat)
        if end < start:
            raise ValueError(f"float {label}: end anchor precedes start anchor")
        regions[label] = (start, end)
    ordered = sorted(regions.items(), key=lambda kv: kv[1][0])
    for (a_label, (_, a_end)), (b_label, (b_start, _)) in zip(ordered, ordered[1:]):
        if b_start <= a_end:
            raise ValueError(f"float regions overlap: {a_label} and {b_label}")
    return regions


# ── blocks and stitching ────────────────────────────────────────────────────
def _body_span(lines: list[str]) -> tuple[int, int]:
    # the two level-1 lines are the duplicated article title; the body opens at the
    # first sub-heading, so everything before it (abstract, author list, endorsement) drops
    start = next(i for i, line in enumerate(lines) if re.match(r'#{2,}\s', line))
    end = next(i for i, line in enumerate(lines) if _BODY_END_RE.match(line))
    return start, end


def _units(lines: list[str], span: tuple[int, int], excised: set[int]) -> list[tuple[str, str]]:
    """Blank-line-separated blocks of the body, floats already removed, classified
    as ('head', title) or ('prose', text) and stitched across the float cuts."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for i in range(*span):
        if i in excised or not lines[i].strip():
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(lines[i])
    if current:
        blocks.append(current)

    units: list[tuple[str, str]] = []
    pending: str | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            units.append(('prose', pending))
            pending = None

    for block in blocks:
        first = block[0].strip()
        text = ' '.join('\n'.join(block).split())
        if first.startswith('#'):
            flush()
            units.append(('head', text.lstrip('#').strip()))
            continue
        if first.startswith('|') or _NOISE_RE.match(first):
            continue
        # a heading that lost its '#' markers: short, unterminated, sentence-cased
        if len(text) < HEADING_MAX_CHARS and not _TERM_RE.search(text) and re.match(r'[A-Z][a-z]', text):
            flush()
            units.append(('head', text))
            continue
        if pending is not None and not _TERM_RE.search(pending):
            # keep a trailing '-' or '/' glued: the grounding tokeniser splits on
            # both, so omitting the space preserves the source token stream exactly
            glue = '' if pending[-1] in '-/' else ' '
            pending = pending + glue + text
        else:
            flush()
            pending = text
    flush()
    return units


# ── table helpers ───────────────────────────────────────────────────────────
def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip('|').split('|')]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(_SEP_CELL_RE.match(c) for c in cells)


def _grid(lines: list[str], region: tuple[int, int]) -> list[list[str]]:
    start, end = region
    return [_cells(lines[i]) for i in range(start, end + 1)
            if lines[i].strip().startswith('|') and not _is_separator(_cells(lines[i]))]


def _markdown(lines: list[str], region: tuple[int, int]) -> str:
    """Render a table with its caption, cells, and footnote in source order.

    Keep repeated header cells because the converter flattens spanning headers.
    Add a Markdown separator and reject tables with uneven row widths.
    """
    start, end = region
    before, rows, after = [], [], []
    for i in range(start, end + 1):
        line = lines[i].strip()
        if not line or _NOISE_RE.match(line):
            continue
        if line.startswith('|'):
            cells = _cells(line)
            if not _is_separator(cells):
                rows.append(cells)
        elif rows:
            after.append(line)
        else:
            before.append(line)

    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"table rows have inconsistent cell counts {sorted(widths)}; "
                         f"cannot render as markdown without guessing alignment")
    table = ['| ' + ' | '.join(rows[0]) + ' |',
             '| ' + ' | '.join(['---'] * widths.pop()) + ' |']
    table += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]

    parts = ['\n'.join(before), '\n'.join(table), '\n'.join(after)]
    return '\n\n'.join(p for p in parts if p)


# ── node assembly ───────────────────────────────────────────────────────────
def _metadata(filename: str, section_title: str | None, rec_number: str | None, node_kind: str,
              grade: tuple[str | None, str | None, str | None, str | None], text: str) -> dict:
    cor, evidence, raw, system = grade
    return {
        'source_document': filename,
        'organization': ORGANIZATION,
        'template': TEMPLATE,
        'section_title': section_title,
        'rec_number': rec_number,
        'node_kind': node_kind,
        'class_of_recommendation': cor,
        'evidence_grade': evidence,
        'grade_raw': raw,
        'grading_system': system,
        'char_count': len(text),
        'token_count': None,
        'parent_id': None,
        'chunk_index': None,
        'oversized': None,
        'dedup_status': 'n/a',
    }


def _node(node_type: str, text: str, meta: dict) -> dict:
    return {'node_id': str(uuid.uuid4()), 'node_type': node_type, 'text': text, 'metadata': meta}


_UNGRADED = (None, None, None, None)


def _context(text: str, filename: str, section: str | None) -> dict:
    return _node('parent', text, _metadata(filename, section, None, 'practice_point', _UNGRADED, text))


# ── float emitters ──────────────────────────────────────────────────────────
def _emit_float(label: str, lines: list[str], region: tuple[int, int],
                filename: str, section: str | None) -> list[dict]:
    """Emit one node for a whole table.

    Tables 2 through 4 are recommendations. Tables 1 and 5 are context. Set
    ATTD_limited when the rows use a section-symbol marker that the table's
    footnote defines. In this source that occurs in both rows of Table 4.
    """
    text = _markdown(lines, region)
    if label not in _TARGET_TABLES:
        return [_context(text, filename, section)]

    body = '\n'.join(lines[region[0]:region[1] + 1])
    caveat = _FOOTNOTE_SECTION_RE.search(lines[region[1]].strip())
    limited = bool(_LIMITED_RE.search(body))
    if limited and not caveat:
        raise ValueError(f"{label} carries a section-symbol marker but its footnote "
                         f"does not define one")
    grade = ((None, EVIDENCE_LIMITED, caveat.group(0).strip(), GRADING_SYSTEM) if limited
             else (None, None, None, GRADING_SYSTEM))
    return [_node('parent', text,
                  _metadata(filename, section, label.replace('Table ', 'T'),
                            'recommendation', grade, text))]


# ── document assembly ───────────────────────────────────────────────────────
def build_parent_nodes(text: str, filename: str) -> list[dict]:
    """Prose in document order, with each float's nodes inserted immediately after
    the paragraph that cites it -- per the context/recommendation join convention,
    emission order is what makes context render beside its recommendations."""
    lines = text.splitlines()
    regions = _validate_map(lines)
    excised = {i for start, end in regions.values() for i in range(start, end + 1)}
    units = _units(lines, _body_span(lines), excised)

    citations = {label: citation for label, _, _, citation in _FLOAT_MAP if citation}
    placed: set[str] = set()
    nodes: list[dict] = []
    section: str | None = None

    for kind, payload in units:
        if kind == 'head':
            section = payload
            continue
        nodes.append(_context(payload, filename, section))
        for label, citation in citations.items():
            if label not in placed and citation in payload:
                nodes.extend(_emit_float(label, lines, regions[label], filename, section))
                placed.add(label)

    missing = set(citations) - placed
    if missing:
        raise ValueError(f"floats with no in-prose citation, so nowhere to attach: {sorted(missing)}")
    return nodes


def process_file(path: Path, encoder, verbose: bool = False) -> list[dict]:
    nodes = build_parent_nodes(path.read_text(encoding="utf-8"), path.name)

    out: list[dict] = []
    for n in nodes:
        n['metadata']['token_count'] = tokens.count_tokens(n['text'], encoder)
        out.append(n)
        # Only a genuinely oversized node gets token-chunked; short nodes stay whole.
        if n['metadata']['parent_id'] is None and (n['metadata']['token_count'] or 0) > CHUNK_MAX:
            out.extend(chunk_parent(n, encoder))
    return out


def main():
    parser = io_utils.build_arg_parser("ATTD Time in Range consensus chunking pipeline")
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
