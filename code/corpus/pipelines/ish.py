"""ISH Global Hypertension Practice Guidelines chunking pipeline.

Tracks Section/sub-section headings and ESSENTIAL/OPTIMAL tier bands (both heading
and inline markers) to emit atomic tiered recommendation nodes and attach referenced
figures/tables as context.

Usage:
    python -m pipelines.ish [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ISH"
TEMPLATE = "ish"

_GRADING_SYSTEM = "ISH_Essential_Optimal"


# ── structural anchors ──────────────────────────────────────────────────────
# Matched on TEXT, not hash count: "### Section 3" and "#### Section 4" mark the
# same construct. Two shapes -- top-level "Section N: Title" and numbered
# sub-sections "8.1 Lifestyle Modifications" / "10.3 Hypertension in Pregnancy".
_SEC_RE = re.compile(
    r'^\s*#{1,6}\s+(?:Section\s+(?P<num>\d+)\s*[:.]\s*(?P<title>.+?)'
    r'|(?P<subnum>\d+\.\d+)\s+(?P<subtitle>.+?))\s*$')

# Tier marker in heading position. Case-SENSITIVE: the markers are always
# uppercase, and a lowercase "Optimal management ..." heading must not match.
# The optional "Recommendations" prefix covers "##### Recommendations ESSENTIAL"
# (L890); anything trailing becomes the sub-heading, covering
# "#### ESSENTIAL Lifestyle adjustment" (L1001).
_TIER_HEAD_RE = re.compile(
    r'^\s*#{1,6}\s+(?:Recommendations?\s*[:\s]\s*)?'
    r'(?P<tier>ESSENTIAL\s+OPTIMAL|ESSENTIAL|OPTIMAL)\b(?P<rest>.*)$')
# Tier marker opening a paragraph instead of a heading -- 7 of these in 10.3
# and 10.4. The paragraph itself is the recommendation.
_TIER_INLINE_RE = re.compile(r'^(?P<tier>ESSENTIAL|OPTIMAL)\s+(?P<rest>[A-Z].+?)\s*$')

_HEAD_RE = re.compile(r'^\s*#{1,6}\s+(?P<title>.+?)\s*$')
# Sub-headings that label nothing useful and would only clutter context nodes.
_NOISE_HEAD_RE = re.compile(r'^(Recommendations?|Statements?|Background)$', re.IGNORECASE)

# Both top-level glyphs, used interchangeably within one run.
_BULLET_RE = re.compile(r'^\s*(?P<glyph>[-•])\s+(?P<text>.+?)\s*$')
# Sub-items: lettered "a." .. "i." (8.3) and dash-led items (10.5). Neither is
# ever a top-level bullet in the body, so both always fold into the bullet above.
_SUBITEM_RE = re.compile(r'^\s*(?:[a-z]\.|[–—])\s+(?P<text>.+?)\s*$')

_TABLE_CAP_RE = re.compile(r'^\s*(?P<key>Table\s+(?P<n>\d+))\.\s*(?P<title>.*?)\s*$')
_FIG_CAP_RE = re.compile(r'^\s*(?P<key>Figure\s+(?P<n>\d+))\.\s*(?P<title>.*?)\s*$')
# "Table 8", "Figures 2-4", "Tables 1 and 2" -> the floats a line refers to.
_CITE_RE = re.compile(
    r'\b(?P<kind>Tables?|Figures?)\s+(?P<a>\d+)'
    r'(?:\s*[–—-]\s*(?P<b>\d+))?')

# ── noise ───────────────────────────────────────────────────────────────────
_PAGE_LINE_RE = re.compile(r'^\s*<!--.*?-->\s*$')
_FENCE_RE = re.compile(r'^\s*```')
_MERMAID_LABEL_RE = re.compile(r'"([^"]*)"')
# "$ ^{116-121} $" reference markup trailing a heading.
_SUPERSCRIPT_RE = re.compile(r'\s*\$\s*\^\{[^}]*\}\s*\$')

_TIER_VALUES = {"ESSENTIAL": "ESSENTIAL", "OPTIMAL": "OPTIMAL",
                "ESSENTIAL OPTIMAL": "ESSENTIAL_OPTIMAL"}
_TIER_LETTER = {"ESSENTIAL": "E", "OPTIMAL": "O", "ESSENTIAL_OPTIMAL": "EO", None: "U"}


# ── text helpers ────────────────────────────────────────────────────────────
def _is_blank(line: str) -> bool:
    return not line.strip() or bool(_PAGE_LINE_RE.match(line))


def _clean_title(title: str) -> str:
    return _SUPERSCRIPT_RE.sub('', title).strip()


def _mermaid_label(label: str) -> str:
    """One mermaid node label as readable text. A label carries its own line
    breaks as "<br/>" or a literal "\\n"; both become " | " so the label stays
    one line without losing the author's grouping."""
    text = label.replace('<br/>', '\n').replace('<br>', '\n').replace('\\n', '\n')
    text = re.sub(r'\s*\n\s*', ' | ', text)
    return " ".join(text.split()).strip(' |')


# ── floats: tables and mermaid figures ──────────────────────────────────────
def _scan_floats(lines: list[str]) -> list[dict]:
    """Find tables and figures as {key, start, end, text}.

    A table starts with a numbered caption followed by pipe rows. A figure
    starts with a Mermaid fence followed by its numbered caption.
    """
    floats: list[dict] = []
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i]

        m = _TABLE_CAP_RE.match(line)
        if m:
            j = i + 1
            while j < n and _is_blank(lines[j]):
                j += 1
            if j < n and lines[j].lstrip().startswith('|'):
                rows, last, k = [], j, j
                while k < n and (lines[k].lstrip().startswith('|') or _is_blank(lines[k])):
                    if lines[k].lstrip().startswith('|'):
                        rows.append(lines[k].strip())
                        last = k
                    k += 1
                floats.append({
                    'key': m.group('key'),
                    'start': i, 'end': last,
                    'text': "\n".join([line.strip()] + rows),
                })
                i = last + 1
                continue

        if _FENCE_RE.match(line):
            k = i + 1
            body: list[str] = []
            while k < n and not _FENCE_RE.match(lines[k]):
                # A "subgraph X[...]" wrapper label is a layout artifact, not
                # content, and is dropped before the labels are read.
                if not lines[k].lstrip().startswith('subgraph'):
                    body.append(lines[k])
                k += 1
            # Scanned over the JOINED block, not line by line: Figure 3 writes a
            # single node label across three source lines, so a per-line regex
            # pairs the wrong quotes and yields fragments like '] --> B['.
            labels: list[str] = []
            for lm in _MERMAID_LABEL_RE.finditer("\n".join(body)):
                text = _mermaid_label(lm.group(1))
                if len(text) > 2 and text not in labels:
                    labels.append(text)
            c = k + 1
            while c < n and _is_blank(lines[c]):
                c += 1
            fm = _FIG_CAP_RE.match(lines[c]) if c < n else None
            if fm and labels:
                floats.append({
                    'key': fm.group('key'),
                    'start': i, 'end': c,
                    'text': "\n".join([lines[c].strip()] + labels),
                })
                i = c + 1
                continue
            i = k + 1
            continue

        i += 1
    return floats


def _resolve_float_sections(lines: list[str], floats: list[dict],
                            sec_of: list[int | None]) -> None:
    """Assign each table or figure to the first section that cites it.

    Page-layout placement put seven of eighteen items under the wrong physical
    section. Follow citations through other figures and tables as needed.
    Use physical placement when there is no citation.
    """
    owner = {}
    for idx, f in enumerate(floats):
        for k in range(f['start'], f['end'] + 1):
            owner[k] = idx

    cites: dict[str, list[int]] = {}
    for i, line in enumerate(lines):
        if _is_blank(line) or line.lstrip().startswith('|'):
            continue
        for m in _CITE_RE.finditer(line):
            kind = 'Table' if m.group('kind').lower().startswith('table') else 'Figure'
            lo = int(m.group('a'))
            hi = int(m.group('b')) if m.group('b') else lo
            for num in range(lo, min(hi, lo + 8) + 1):
                cites.setdefault(f"{kind} {num}", []).append(i)

    def resolve(idx: int, seen: frozenset[int]) -> int | None:
        f = floats[idx]
        for line_no in cites.get(f['key'], []):
            if f['start'] <= line_no <= f['end']:
                continue                       # a caption never cites itself
            host = owner.get(line_no)
            if host is not None:
                if host in seen:
                    continue
                via = resolve(host, seen | {idx})
                if via is not None:
                    return via
                continue
            if sec_of[line_no] is not None:
                return sec_of[line_no]
        return sec_of[f['start']]

    for idx, f in enumerate(floats):
        f['section'] = resolve(idx, frozenset({idx}))


# ── body window ─────────────────────────────────────────────────────────────
def _sections(lines: list[str]) -> list[dict]:
    """Every section heading as {line, num, title}, in document order."""
    out = []
    for i, line in enumerate(lines):
        m = _SEC_RE.match(line)
        if not m:
            continue
        if m.group('num'):
            num, title = m.group('num'), f"Section {m.group('num')}: {m.group('title')}"
        else:
            num, title = m.group('subnum'), f"{m.group('subnum')} {m.group('subtitle')}"
        out.append({'line': i, 'num': num, 'title': _clean_title(title)})
    return out


def _body_window(sections: list[dict]) -> tuple[int, int]:
    """(start, end) line indices of the clinical body: the "Section 2" heading
    up to the "Section 11" heading.

    Section 1 is front matter -- title page, table of contents, remit,
    motivation, development process and committee composition. Section 11 is a
    bibliography of other societies' guidelines and vendor URLs, which on
    fallback_generic put 30 citations into the recommendation tier."""
    start = next((s['line'] for s in sections if s['num'] == '2'), 0)
    end = next((s['line'] for s in sections if s['num'] == '11'), None)
    return start, end if end is not None else len(sections)


# ── body scanner ────────────────────────────────────────────────────────────
def _scan_body(lines: list[str], start: int, end: int, sec_index: list[int | None],
               floats: list[dict]) -> tuple[list[dict], list[dict]]:
    """Walk the body into (recommendations, prose_blocks).

    recommendations: {line, section, tier, raw, text}
    prose_blocks   : {line, section, tier, subhead, text}
    """
    skip = {}
    for f in floats:
        for k in range(f['start'], f['end'] + 1):
            skip[k] = f['end']

    recs: list[dict] = []
    prose_blocks: list[dict] = []

    section = sec_index[start]
    tier = raw_marker = subhead = None
    buf: list[str] = []
    buf_line = None
    last_rec: dict | None = None      # target for "a." / dash sub-items
    open_rec: dict | None = None      # target for plain bullets, after a ':' bullet

    def flush_prose():
        nonlocal buf, buf_line
        text = "\n".join(x.strip() for x in buf if x.strip()).strip()
        if text:
            prose_blocks.append({'line': buf_line, 'section': section, 'tier': tier,
                                 'raw': raw_marker if tier else None,
                                 'subhead': subhead, 'text': text})
        buf, buf_line = [], None

    def fold(target: dict, text: str) -> None:
        target['text'] = f"{target['text']}\n{text}"

    i = start
    while i < end:
        if i in skip:
            flush_prose()
            last_rec = open_rec = None
            i = skip[i] + 1
            continue

        line = lines[i]
        if _is_blank(line):
            i += 1
            continue

        m = _SEC_RE.match(line)
        if m:
            flush_prose()
            section = sec_index[i]
            tier = raw_marker = subhead = None
            last_rec = open_rec = None
            i += 1
            continue

        m = _TIER_HEAD_RE.match(line)
        if m:
            flush_prose()
            tier = _TIER_VALUES[" ".join(m.group('tier').split()).upper()]
            raw_marker = line.strip()
            subhead = None
            last_rec = open_rec = None
            rest = m.group('rest').strip()
            if rest:
                # "#### ESSENTIAL Lifestyle adjustment" (L1001, the only one) is
                # a two-row box in the PDF whose ESSENTIAL row has no body of its
                # own -- the trailing words ARE the recommendation, not a label.
                last_rec = {'line': i, 'section': section, 'tier': tier,
                            'raw': raw_marker, 'text': rest}
                recs.append(last_rec)
            i += 1
            continue

        m = _TIER_INLINE_RE.match(line)
        if m:
            flush_prose()
            # An inline prefix tiers ONLY its own paragraph. It is a row label in
            # a small PDF table, not a band header: in 10.3 the ESSENTIAL/OPTIMAL
            # pairs cover BP measurement and investigation, while the Management
            # of Hypertension bullets that follow them are untiered. Letting an
            # inline marker open a band gave those seven bullets a tier the
            # source never assigned.
            local = _TIER_VALUES[m.group('tier').upper()]
            last_rec = {'line': i, 'section': section, 'tier': local,
                        'raw': m.group('tier'), 'text': m.group('rest')}
            recs.append(last_rec)
            open_rec = None
            i += 1
            continue

        if _FENCE_RE.match(line):
            # An uncaptioned fence -- not a float, and never recommendation text.
            flush_prose()
            last_rec = open_rec = None
            i += 1
            while i < end and not _FENCE_RE.match(lines[i]):
                i += 1
            i += 1
            continue

        m = _HEAD_RE.match(line)
        if m:
            flush_prose()
            title = _clean_title(m.group('title'))
            subhead = None if _NOISE_HEAD_RE.match(title) else title
            last_rec = open_rec = None
            i += 1
            continue

        if line.lstrip().startswith('|') or _TABLE_CAP_RE.match(line) or _FIG_CAP_RE.match(line):
            i += 1
            continue

        m = _SUBITEM_RE.match(line)
        if m and last_rec is not None:
            fold(last_rec, m.group('text'))
            i += 1
            continue

        m = _BULLET_RE.match(line)
        if m:
            text = m.group('text')
            if open_rec is not None:
                fold(open_rec, text)
                i += 1
                continue
            # Flush first, so a prose run interrupted by a bullet is never
            # rejoined across it -- a context node must stay contiguous source.
            flush_prose()
            last_rec = {'line': i, 'section': section, 'tier': tier,
                        'raw': raw_marker if tier else None, 'text': text}
            recs.append(last_rec)
            # A bullet ending in ':' introduces a sub-list whose items are
            # written with ordinary bullet glyphs (10.5 L1093, S5 L402).
            open_rec = last_rec if text.rstrip().endswith(':') else None
            i += 1
            continue

        last_rec = open_rec = None
        if buf_line is None:
            buf_line = i
        buf.append(line)
        i += 1

    flush_prose()
    return recs, prose_blocks


# ── node construction ───────────────────────────────────────────────────────
def _make_parent(text: str, filename: str, section_title: str | None,
                 rec_number: str | None, node_kind: str,
                 cor: str | None, grade_raw: str | None) -> dict:
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': text,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': section_title,
            'rec_number': rec_number,
            'node_kind': node_kind,
            'class_of_recommendation': cor,
            'evidence_grade': None,          # ISH grades no evidence
            'grade_raw': grade_raw,
            'grading_system': _GRADING_SYSTEM if cor else None,
            'char_count': len(text),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        }
    }


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    lines = text.splitlines()
    sections = _sections(lines)
    start, end = _body_window(sections)

    # sec_index[i] = index into `sections` of the section line i belongs to.
    sec_index: list[int | None] = [None] * len(lines)
    starts = {s['line']: k for k, s in enumerate(sections)}
    cur = None
    for i in range(len(lines)):
        cur = starts.get(i, cur)
        sec_index[i] = cur

    floats = _scan_floats(lines)
    _resolve_float_sections(lines, floats, sec_index)

    body_sections = {k for k in range(len(sections)) if start <= sections[k]['line'] < end}
    recs, prose_blocks = _scan_body(lines, start, end, sec_index, floats)

    def title_of(idx: int | None) -> str | None:
        return sections[idx]['title'] if idx is not None else None

    def num_of(idx: int | None) -> str:
        return sections[idx]['num'] if idx is not None else "0"

    entries: list[tuple[int, int, dict]] = []
    counters: dict[tuple[str, str], int] = {}

    for rec in recs:
        tier = rec['tier']
        letter = _TIER_LETTER[tier]
        key = (num_of(rec['section']), letter)
        counters[key] = counters.get(key, 0) + 1
        rec_number = f"S{key[0]}-{letter}{counters[key]}"
        node = _make_parent(rec['text'], filename, title_of(rec['section']), rec_number,
                            "recommendation", tier, rec['raw'] if tier else None)
        entries.append((rec['section'] if rec['section'] is not None else -1, rec['line'], node))

    for block in prose_blocks:
        node_text = (f"{block['subhead']}\n\n{block['text']}"
                     if block['subhead'] else block['text'])
        # Prose carries the tier of the band it sits in; a float does not,
        # because its physical band is meaningless after reattachment.
        node = _make_parent(node_text, filename, title_of(block['section']), None,
                            "practice_point", block['tier'],
                            block['raw'] if block.get('raw') else None)
        entries.append((block['section'] if block['section'] is not None else -1,
                        block['line'], node))

    for f in floats:
        if f['section'] not in body_sections:
            continue
        node = _make_parent(f['text'], filename, title_of(f['section']), None,
                            "practice_point", None, None)
        entries.append((f['section'], f['start'], node))

    entries.sort(key=lambda e: (e[0], e[1]))
    return [node for _, _, node in entries]


def process_file(path: Path, encoder, verbose: bool = False) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)

    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for node in parent_nodes:
        all_nodes.append(node)
        # Only token-chunk a genuinely oversized node. A short recommendation
        # keeps its full verbatim text and gets NO lone duplicate child (that
        # lone-child == parent was the 99% duplicate-node defect).
        tc = node['metadata'].get('token_count')
        if not (tc and tc > CHUNK_MAX):
            continue
        # Re-anchor sub-chunks on the node they belong to rather than nesting.
        # build_graph maps node_type=="parent" to :Recommendation and everything
        # else to :Chunk, and hier_rec_retrieval.py:85 resolves a chunk hit back
        # with a SINGLE hop, so a depth-2 chunk would be searchable but could
        # never be traced to its recommendation.
        anchor = node['metadata'].get('parent_id') or node['node_id']
        for sub in chunk_parent(node, encoder):
            sub['metadata']['parent_id'] = anchor
            all_nodes.append(sub)
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("ISH 2020 Hypertension chunking pipeline")
    args = parser.parse_args()

    manifest_df = io_utils.load_manifest(args.manifest)
    files = io_utils.discover_files(manifest_df, TEMPLATE, io_utils.CORPUS_ROOT,
                                    args.files, args.limit)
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
