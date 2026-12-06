"""AASLD Practice Guidance chunking pipeline.

Extracts boxed guidance statements and key points moved to the back matter of
manuscript-layout documents, synthesizes document-order IDs (GS*/KP*), attaches
section titles, and captures body narrative as context nodes while dropping references.

Usage:
    python -m pipelines.aasld [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "AASLD"
TEMPLATE = "aasld"
_GRADING_SYSTEM = "AASLD_Guidance_Ungraded"


# ── structural anchors ──────────────────────────────────────────────────────
_HEAD_RE = re.compile(r'^\s*#{1,6}\s+(?P<title>.+?)\s*$')
# Two box headings lost their Markdown markers in conversion. Require the
# label and trailing colon on a line of their own to exclude ordinary prose.
_BOX_RE = re.compile(r'^\s*(?:#{1,6}\s+)?(?P<kind>Key\s+points|Guidance\s+statements)\s*:\s*$',
                     re.IGNORECASE)
_NUM_ITEM_RE = re.compile(r'^\s*(?P<n>\d+)\.\s+(?P<text>.+?)\s*$')
_BULLET_RE = re.compile(r'^\s*[-•∙‣]\s+(?P<text>.+?)\s*$')

# ── tail floats ─────────────────────────────────────────────────────────────
_FIG_CAP_RE = re.compile(r'^\s*(?:#{1,6}\s+)?FIGURE\s+(?P<n>\d+)\.\s*(?P<rest>.*?)\s*$')
_TABLE_LABEL_RE = re.compile(r'^\s*TABLE\s+(?P<n>\d+)\s*$', re.IGNORECASE)
_IMG_RE = re.compile(r'!\[')
_CITE_RE = re.compile(r'\b(?P<kind>Tables?|Figures?)\s+(?P<a>\d+)(?:\s*[–—-]\s*(?P<b>\d+))?')
_MERMAID_LABEL_RE = re.compile(r'"([^"]*)"')

# ── noise ───────────────────────────────────────────────────────────────────
_PAGE_LINE_RE = re.compile(r'^\s*<!--.*?-->\s*$')
_FENCE_RE = re.compile(r'^\s*```')
_SUPERSCRIPT_RE = re.compile(r'\s*\$\s*\^\{[^}]*\}\s*\$')

# ── body window ─────────────────────────────────────────────────────────────
# "DEFINITIONS" opens the clinical body. "PREAMBLE" before it is scope and
# methods; everything from "Future directions" on is a research agenda,
# acknowledgements, a funding note, a 76-line abbreviation glossary and 491
# references, all of which fallback_generic put into the recommendation tier.
_BODY_START_TITLE = "DEFINITIONS"
_BODY_END_TITLE = "Future directions"

# ── the box -> section map ──────────────────────────────────────────────────
# 19 entries, in document order, one per box between L1490 and L1643. See the
# module docstring for how each was verified. ("GS", title) or ("KP", title)
# the kind is asserted against the block's own heading so a dropped or inserted
# block cannot silently shift the whole map by one.
_GS, _KP = "GS", "KP"
_BOX_SECTIONS: list[tuple[str, str]] = [
    (_KP, "UPDATE ON EPIDEMIOLOGY AND NATURAL HISTORY"),
    (_KP, "MOLECULAR AND CELLULAR PATHOGENESIS"),
    (_GS, "COMORBID CONDITIONS ASSOCIATED WITH NAFLD"),
    (_KP, "Chronic kidney disease (CKD)"),
    (_GS, "Role of alcohol consumption"),
    (_KP, "Role of alcohol consumption"),
    (_GS, "Hypogonadism"),
    (_KP, "ASSOCIATED ENDOCRINE DISORDERS"),
    (_GS, "WHICH PATIENTS SHOULD BE SCREENED FOR THE PRESENCE OF CLINICALLY SIGNIFICANT FIBROSIS?"),
    (_KP, "WHICH PATIENTS SHOULD BE SCREENED FOR THE PRESENCE OF CLINICALLY SIGNIFICANT FIBROSIS?"),
    (_GS, "BIOMARKERS/NITS FOR THE DIAGNOSIS AND ASSESSMENT OF NAFLD"),
    (_KP, "BIOMARKERS/NITS FOR THE DIAGNOSIS AND ASSESSMENT OF NAFLD"),
    (_GS, "Liver protective healthy behaviors (lifestyle intervention)"),
    (_KP, "Liver protective healthy behaviors (lifestyle intervention)"),
    (_GS, "Bariatric surgery"),
    (_KP, "Bariatric surgery"),
    (_GS, "Use of available medications"),
    (_GS, "SURROGATE MARKERS OF HISTOLOGICAL TREATMENT RESPONSE"),
    (_KP, "SURROGATE MARKERS OF HISTOLOGICAL TREATMENT RESPONSE"),
]

# A block's default section, overridden for one item. The page-53 key-point box
# covers CVD and CKD outcomes jointly: its first item is CKD prevalence, its
# second is death from nonhepatic malignancies and cancer screening, which the
# body discusses under "CVD" (L156) -- the only >=7-word verbatim run KP8 shares
# with the body lands there, and the IDF match agrees. Keyed on the synthesised
# rec_number, which _validate_map has already established is stable and unique.
_ITEM_OVERRIDES: dict[str, str] = {
    "KP8": "CVD",
}


# ── helpers ─────────────────────────────────────────────────────────────────
def _is_blank(line: str) -> bool:
    return not line.strip() or bool(_PAGE_LINE_RE.match(line))


def _clean_title(title: str) -> str:
    return _SUPERSCRIPT_RE.sub('', title).strip()


def _is_pipe(line: str) -> bool:
    return line.lstrip().startswith('|')


def _mermaid_label(label: str) -> str:
    """One mermaid node label as readable text. A label carries its own line
    breaks as "<br/>" or a literal "\\n"; both become " | " so the label stays
    one line without losing the author's grouping."""
    text = label.replace('<br/>', '\n').replace('<br>', '\n').replace('\\n', '\n')
    text = re.sub(r'\s*\n\s*', ' | ', text)
    return " ".join(text.split()).strip(' |')


# ── body ────────────────────────────────────────────────────────────────────
def _headings(lines: list[str]) -> list[dict]:
    """Every markdown heading as {line, title}, in document order."""
    out = []
    for i, line in enumerate(lines):
        m = _HEAD_RE.match(line)
        if m:
            out.append({'line': i, 'title': _clean_title(m.group('title'))})
    return out


def _body_window(headings: list[dict]) -> tuple[int, int]:
    """(start, end) line indices of the clinical body: the DEFINITIONS heading
    up to the "Future directions" heading."""
    start = next((h['line'] for h in headings if h['title'] == _BODY_START_TITLE), 0)
    end = next((h['line'] for h in headings if h['title'] == _BODY_END_TITLE and h['line'] > start),
               None)
    return start, end


def _body_sections(lines: list[str], headings: list[dict],
                   start: int, end: int) -> list[dict]:
    """One prose context block per body heading: {line, title, text}.

    Every non-blank, non-heading line under the heading is kept on its own line
    of the node, so a paragraph the converter split across a "<!-- page N -->"
    marker stays in one node instead of becoming two. Headings with no prose
    (pure section dividers) emit nothing."""
    inside = [h for h in headings if start <= h['line'] < end]
    out = []
    for k, h in enumerate(inside):
        stop = inside[k + 1]['line'] if k + 1 < len(inside) else end
        body = [lines[j].strip() for j in range(h['line'] + 1, stop)
                if not _is_blank(lines[j])]
        if body:
            out.append({'line': h['line'], 'title': h['title'], 'text': "\n".join(body)})
    return out


# ── boxes ───────────────────────────────────────────────────────────────────
def _scan_boxes(lines: list[str]) -> list[dict]:
    """Read guidance-statement and key-point items in document order.

    Return {line, kind, items} blocks with {line, text} items. A block ends at
    another heading, a fence, a table row, or a figure caption. Keep items
    with missing bullet glyphs because the converter dropped some.
    """
    n = len(lines)
    blocks: list[dict] = []
    i = 0
    while i < n:
        m = _BOX_RE.match(lines[i])
        if not m:
            i += 1
            continue
        kind = _GS if m.group('kind').lower().startswith('guidance') else _KP
        block = {'line': i, 'kind': kind, 'items': []}
        blocks.append(block)
        j = i + 1
        while j < n:
            line = lines[j]
            if _is_blank(line):
                j += 1
                continue
            if _BOX_RE.match(line):
                break
            if _HEAD_RE.match(line) or _FENCE_RE.match(line) or _is_pipe(line) \
                    or _FIG_CAP_RE.match(line) or _TABLE_LABEL_RE.match(line):
                break
            im = _NUM_ITEM_RE.match(line) or _BULLET_RE.match(line)
            text = im.group('text') if im else line.strip()
            block['items'].append({'line': j, 'text': text})
            j += 1
        i = j
    return blocks


def _validate_map(blocks: list[dict], headings: list[dict],
                  start: int, end: int) -> None:
    """Verify the hand-authored map against the source before assigning headings to items."""
    if len(blocks) != len(_BOX_SECTIONS):
        raise ValueError(
            f"AASLD: found {len(blocks)} Guidance/Key-point blocks, "
            f"_BOX_SECTIONS maps {len(_BOX_SECTIONS)}; the map must be re-read "
            f"against the source before this file can be trusted")
    for k, (block, (kind, title)) in enumerate(zip(blocks, _BOX_SECTIONS)):
        if block['kind'] != kind:
            raise ValueError(
                f"AASLD: block {k + 1} at line {block['line'] + 1} is {block['kind']}, "
                f"_BOX_SECTIONS expects {kind}")
    body_titles = {h['title'] for h in headings if start <= h['line'] < end}
    missing = sorted(({t for _, t in _BOX_SECTIONS} | set(_ITEM_OVERRIDES.values())) - body_titles)
    if missing:
        raise ValueError(f"AASLD: the box map names headings absent from the body: {missing}")

    # The blocks are printed in body order, so the sections they map onto must be
    # non-decreasing in the body. This is the one check on the map that does not
    # reuse the content reasoning the map was built from: shifting any single
    # block by one shows up here as an inversion. Compared at SECTION granularity
    # (an ALL-CAPS heading is a section, a mixed-case one a subsection -- markdown
    # depth does not track the real hierarchy in this document) because one box
    # pair is mapped parent-and-child. Per-item overrides are exempt; they move
    # one item inside a block, not the block.
    line_of = {h['title']: h['line'] for h in headings}
    section_of, cur = {}, None
    for h in headings:
        if start <= h['line'] < end:
            if h['title'] == h['title'].upper():
                cur = h['title']
            section_of[h['title']] = cur
    prev, prev_title = -1, None
    for k, (_, title) in enumerate(_BOX_SECTIONS, 1):
        at = line_of[section_of[title]]
        if at < prev:
            raise ValueError(
                f"AASLD: block {k} maps to {title!r} (section {section_of[title]!r}, "
                f"L{at + 1}) but block {k - 1} mapped forward of it to {prev_title!r} "
                f"(L{prev + 1}); the map is no longer in body order")
        prev, prev_title = max(prev, at), title


# ── tail figures and tables ─────────────────────────────────────────────────
def _scan_figures(lines: list[str], tail_start: int) -> list[dict]:
    """Return one node per figure, with its key, number, start, and text.

    Read Mermaid labels across the joined fence so multiline labels stay
    together. Figure 3 has no fence and is represented by its caption.
    """
    n = len(lines)
    figs: list[dict] = []
    labels: list[str] = []
    i = tail_start
    while i < n:
        line = lines[i]

        if _FENCE_RE.match(line):
            k = i + 1
            body: list[str] = []
            while k < n and not _FENCE_RE.match(lines[k]):
                # A "subgraph X[...]" wrapper label is a layout artifact.
                if not lines[k].lstrip().startswith('subgraph'):
                    body.append(lines[k])
                k += 1
            labels = []
            for lm in _MERMAID_LABEL_RE.finditer("\n".join(body)):
                text = _mermaid_label(lm.group(1))
                if len(text) > 2 and text not in labels:
                    labels.append(text)
            i = k + 1
            continue

        m = _FIG_CAP_RE.match(line)
        if m:
            caption = [f"FIGURE {m.group('n')}. {m.group('rest')}".strip()]
            j = i + 1
            while j < n:
                nxt = lines[j]
                if _is_blank(nxt):
                    j += 1
                    continue
                # Stop before anything that belongs to the NEXT float.
                if (_FENCE_RE.match(nxt) or _FIG_CAP_RE.match(nxt) or _is_pipe(nxt)
                        or _TABLE_LABEL_RE.match(nxt) or _IMG_RE.search(nxt)
                        or _HEAD_RE.match(nxt)):
                    break
                caption.append(nxt.strip())
                j += 1
            figs.append({'key': f"Figure {m.group('n')}", 'num': int(m.group('n')),
                         'start': i, 'text': "\n".join(caption + labels)})
            labels = []
            i = j
            continue

        i += 1
    return figs


def _scan_tables(lines: list[str], tail_start: int) -> list[dict]:
    """Return one node per table, with its key, number, start, and text.

    Find manuscript pages with pipe rows and retain their captions, labels,
    notes, and abbreviations. Join adjacent regions when the first ends
    with a pipe row and the next begins with one. This rejoins Table 5
    across pages 73 and 74.
    """
    n = len(lines)
    regions: list[list[int]] = []
    cur: list[int] = []
    for i in range(tail_start, n):
        if _PAGE_LINE_RE.match(lines[i]):
            regions.append(cur)
            cur = []
            continue
        if lines[i].strip():
            cur.append(i)
    regions.append(cur)

    regions = [r for r in regions if any(_is_pipe(lines[j]) for j in r)]

    merged: list[list[int]] = []
    for r in regions:
        if merged and _is_pipe(lines[merged[-1][-1]]) and _is_pipe(lines[r[0]]):
            merged[-1] = merged[-1] + r
            continue
        merged.append(r)

    return [{'key': f"Table {k + 1}", 'num': k + 1, 'start': r[0],
             'text': "\n".join(lines[j].strip() for j in r)}
            for k, r in enumerate(merged)]


def _cite_sections(lines: list[str], start: int, end: int) -> dict[str, str]:
    """float key -> title of the body section that cites it FIRST.

    Same rule as the ISH leg. Only the body window counts, so a float mentioned
    solely from a dropped section (Table 7, cited from "Future directions") gets
    no section and falls back."""
    out: dict[str, str] = {}
    title = None
    for i in range(start, end):
        line = lines[i]
        m = _HEAD_RE.match(line)
        if m:
            title = _clean_title(m.group('title'))
            continue
        if _is_blank(line) or _is_pipe(line):
            continue
        for c in _CITE_RE.finditer(line):
            kind = 'Table' if c.group('kind').lower().startswith('table') else 'Figure'
            lo = int(c.group('a'))
            hi = int(c.group('b')) if c.group('b') else lo
            for num in range(lo, min(hi, lo + 8) + 1):
                out.setdefault(f"{kind} {num}", title)
    return out


# ── node construction ───────────────────────────────────────────────────────
def _make_parent(text: str, filename: str, section_title: str | None,
                 rec_number: str | None, node_kind: str) -> dict:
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
            # A "Guidance" is not bound by GRADE (preamble, L34), so there is no
            # class, no evidence grade and no tag to quote. grading_system records
            # that this is by design, not a failed parse.
            'class_of_recommendation': None,
            'evidence_grade': None,
            'grade_raw': None,
            'grading_system': _GRADING_SYSTEM,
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
    headings = _headings(lines)
    start, end = _body_window(headings)
    if end is None:
        raise ValueError(f"AASLD: body window not found in {filename}")

    blocks = _scan_boxes(lines)
    _validate_map(blocks, headings, start, end)

    tail_start = blocks[-1]['line'] if blocks else end
    figures = _scan_figures(lines, tail_start)
    tables = _scan_tables(lines, tail_start)
    cited = _cite_sections(lines, start, end)

    # (sort key, source line, node). Body prose sorts with its own section; the
    # boxed items follow the body section they were mapped onto, so the explorer
    # renders a guidance statement next to the prose that supports it.
    order = {h['title']: h['line'] for h in headings if start <= h['line'] < end}
    entries: list[tuple[int, int, dict]] = []

    for block in _body_sections(lines, headings, start, end):
        node = _make_parent(block['text'], filename, block['title'], None, "practice_point")
        entries.append((block['line'], block['line'], node))

    gs = kp = 0
    for block, (_, title) in zip(blocks, _BOX_SECTIONS):
        for item in block['items']:
            if block['kind'] == _GS:
                gs += 1
                rec_number, node_kind = f"GS{gs}", "recommendation"
            else:
                kp += 1
                rec_number, node_kind = f"KP{kp}", "practice_point"
            at = _ITEM_OVERRIDES.get(rec_number, title)
            node = _make_parent(item['text'], filename, at, rec_number, node_kind)
            entries.append((order[at], item['line'], node))

    for f in figures + tables:
        title = cited.get(f['key'])
        # Uncited floats keep a literal grouping key rather than being forced
        # onto a section they are never referred from.
        fallback = "Figures" if f['key'].startswith('Figure') else "Tables"
        entries.append((order.get(title, end + f['start']), f['start'],
                        _make_parent(f['text'], filename, title or fallback,
                                     None, "practice_point")))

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
        # Only token-chunk a genuinely oversized node. A short guidance statement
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
    parser = io_utils.build_arg_parser("AASLD NAFLD Practice Guidance chunking pipeline")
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
