"""Asia-Pacific Working Party on NAFLD chunking pipeline.

Splits chapter-level Recommendation Statements blocks into atomic numbered
statements with inline grade tags, verifies chapter-number alignment, and drops
reference lists.

Usage:
    python -m pipelines.apac_nafld [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "APAC_NAFLD"
TEMPLATE = "apac_nafld"
_GRADING_SYSTEM = "APAC_NAFLD_GRADE"

# ── structure ───────────────────────────────────────────────────────────────
_HEAD_RE = re.compile(r'^\s*#{1,6}\s+(?P<title>.+?)\s*$')
_PAGE_LINE_RE = re.compile(r'^\s*<!--.*?-->\s*$')
# "$ ^{85} $" reference markers ride along on several headings and captions.
_SUPERSCRIPT_RE = re.compile(r'\s*\$\s*\^\{[^}]*\}\s*\$')

# ── recommendation statements ───────────────────────────────────────────────
# Anchored and requiring a digit after the dot, so Table 3's "10. Case-finding"
# and the "1 Significant alcohol intake" exclusion list cannot match.
_REC_RE = re.compile(r'^\s*(?P<num>\d+\.\d+)\s+(?P<text>\S.*?)\s*$')
# The whole point of the tag: it also marks where a statement ENDS, which is how
# a page-break continuation knows to stop.
_GRADE_RE = re.compile(r'\(\s*(?P<ev>[ABC])\s*(?P<cor>[12])\s*\)\s*$')
# Hashed (P1 L445, P2 L178/L242) or a bare paragraph (P1 L185/L237); absent
# entirely for the 2.1 block.
_REC_LABEL_RE = re.compile(r'^\s*(?:#{1,6}\s+)?Recommendation\s+Statements\s*:?\s*$',
                           re.IGNORECASE)

# ── tables ──────────────────────────────────────────────────────────────────
# The hash prefix is optional because only Table 3 kept one.
_TABLE_CAP_RE = re.compile(r'^\s*(?:#{1,6}\s+)?Table\s+(?P<n>\d+)\s+(?P<cap>[A-Z].*?)\s*$')
_LIST_ITEM_RE = re.compile(r'^\s*\d+\.\s+\S')
_CITE_RE = re.compile(r'\bTable\s+(?P<n>\d+)\b')
# A trailing footnote: a "$ ^{+}45, 46 $" marker line, or an abbreviation gloss.
# The gloss needs TWO semicolons -- one is common in prose, two is not -- and it
# is only ever consulted on a line that directly follows table rows.
_FOOTNOTE_RE = re.compile(r'^\s*\$\s*\^|^\s*[^\s,]{1,40},\s+\S.*;.*;')
# Consecutive non-row lines tolerated inside a table before it is declared over.
_TABLE_GAP = 3

# The chapter list is explicit because markdown depth does not track the real
# hierarchy (see the module docstring). It is not taken on trust: every entry
# must resolve to a heading, the entries must be in document order, and the
# leading digit of every statement number must equal the number of the chapter
# the statement physically sits in. _validate_chapters enforces all of it.
_CHAPTERS: dict[str, list[tuple[int, str]]] = {
    "part1": [(1, "Introduction"), (2, "Definitions"), (3, "Epidemiology"),
              (4, "Diagnosis"), (5, "Screening"), (6, "Assessment")],
    "part2": [(7, "Management"), (8, "Special groups")],
}
# Back matter starts at whichever of these appears first after the last chapter.
_BODY_END_TITLES = ("Acknowledgment", "Acknowledgement", "References")


# ── helpers ─────────────────────────────────────────────────────────────────
def _is_blank(line: str) -> bool:
    return not line.strip() or bool(_PAGE_LINE_RE.match(line))


def _is_pipe(line: str) -> bool:
    return line.lstrip().startswith('|')


def _clean_title(title: str) -> str:
    return _SUPERSCRIPT_RE.sub('', title).strip()


def _headings(lines: list[str]) -> list[dict]:
    """Every markdown heading as {line, title}, in document order."""
    return [{'line': i, 'title': _clean_title(m.group('title'))}
            for i, line in enumerate(lines) if (m := _HEAD_RE.match(line))]


def _pick_part(headings: list[dict]) -> str:
    """Identify the part by its chapter headings.

    The filenames vary in whitespace, hyphenation, and URL encoding.
    """
    titles = {h['title'] for h in headings}
    hits = [part for part, chapters in _CHAPTERS.items()
            if all(t in titles for _, t in chapters)]
    if len(hits) != 1:
        raise ValueError(
            f"APAC_NAFLD: expected exactly one chapter list to match, matched {hits}; "
            f"the chapter map must be re-read against the source")
    return hits[0]


def _body_window(headings: list[dict], chapters: list[tuple[int, str]]) -> tuple[int, int]:
    """(start, end) line indices of the clinical body: the first chapter heading
    up to the first back-matter heading after the last chapter."""
    line_of = {h['title']: h['line'] for h in headings}
    start = line_of[chapters[0][1]]
    last_chapter = line_of[chapters[-1][1]]
    ends = [h['line'] for h in headings
            if h['line'] > last_chapter and h['title'] in _BODY_END_TITLES]
    return start, (min(ends) if ends else len(headings) and headings[-1]['line'] + 1)


# ── recommendation statements ───────────────────────────────────────────────
def _scan_statements(lines: list[str], start: int, end: int) -> list[dict]:
    """Read numbered statements in document order as {num, line, last, text}.

    A line beginning with N.M opens a statement. Continue through nonblank
    lines until the grade tag. This rejoins 6.13 and 7.10 across page breaks
    while keeping later prose out of completed statements.
    """
    out: list[dict] = []
    cur: dict | None = None
    for i in range(start, end):
        line = lines[i]
        m = _REC_RE.match(line)
        if m:
            cur = {'num': m.group('num'), 'line': i, 'last': i, 'text': m.group('text')}
            out.append(cur)
            continue
        if cur is None:
            continue
        if _HEAD_RE.match(line):
            cur = None
            continue
        if _is_blank(line):
            continue
        if _GRADE_RE.search(cur['text']):
            cur = None
            continue
        cur['text'] += ' ' + line.strip()
        cur['last'] = i
    return out


def _statement_spans(lines: list[str], statements: list[dict],
                     start: int) -> list[tuple[int, int]]:
    """Line ranges to carve out of the prose, one per contiguous run of
    statements, widened backwards over blanks to swallow a "Recommendation
    Statements" label line where one was printed."""
    spans: list[tuple[int, int]] = []
    for s in statements:
        if spans and s['line'] - spans[-1][1] <= 8:
            spans[-1] = (spans[-1][0], s['last'])
            continue
        lo = s['line']
        j = lo - 1
        while j >= start and _is_blank(lines[j]):
            j -= 1
        if j >= start and _REC_LABEL_RE.match(lines[j]):
            lo = j
        spans.append((lo, s['last']))
    return spans


# ── tables ──────────────────────────────────────────────────────────────────
def _scan_tables(lines: list[str], start: int, end: int) -> list[dict]:
    """Read tables in document order as {key, num, start, last, text}.

    Start at a Table N caption and look for pipe rows or, in Table 3, numbered
    criteria. Hold intervening lines until another row confirms they belong to
    the table. After the last row, retain only lines shaped like footnotes.
    This preserves conversion fragments between rows and separated abbreviation
    glosses without absorbing the prose that follows.
    """
    tables: list[dict] = []
    i = start
    while i < end:
        m = _TABLE_CAP_RE.match(lines[i])
        if not m:
            i += 1
            continue
        kept: list[int] = []
        rows = 0
        pending: list[int] = []
        j = i + 1
        while j < end:
            line = lines[j]
            if _is_blank(line):
                j += 1
                continue
            if _TABLE_CAP_RE.match(line) or _HEAD_RE.match(line):
                break
            if _is_pipe(line) or _LIST_ITEM_RE.match(line):
                kept.extend(pending)
                pending = []
                kept.append(j)
                rows += 1
                j += 1
                continue
            if len(pending) >= _TABLE_GAP:
                break
            pending.append(j)
            j += 1
        # Whatever is still pending was never followed by a row: keep the run
        # only while it is footnote-shaped, and stop at the first line that is not.
        for k in pending:
            if not (rows and _FOOTNOTE_RE.match(lines[k])):
                break
            kept.append(k)
        if rows:
            # The caption is rebuilt from the match so Table 3's "####" prefix and
            # the "$ ^{85} $" reference marker do not survive into the node text.
            caption = f"Table {m.group('n')} {_clean_title(m.group('cap'))}".strip()
            tables.append({'key': f"Table {m.group('n')}", 'num': int(m.group('n')),
                           'start': i, 'last': kept[-1],
                           'text': "\n".join([caption] + [lines[k].strip() for k in kept])})
            i = kept[-1] + 1
            continue
        i += 1
    return tables


def _cite_chapters(lines: list[str], start: int, end: int,
                   excluded: list[tuple[int, int]],
                   chapter_at) -> dict[str, str]:
    """table key -> title of the chapter that cites it FIRST, the ISH rule.

    Table 1 and Table 3 are each printed in the chapter after the one that refers
    to them, purely because of where the page break fell."""
    out: dict[str, str] = {}
    for i in range(start, end):
        if any(lo <= i <= hi for lo, hi in excluded) or _is_pipe(lines[i]):
            continue
        for c in _CITE_RE.finditer(lines[i]):
            out.setdefault(f"Table {c.group('n')}", chapter_at(i))
    return out


# ── validation ──────────────────────────────────────────────────────────────
def _validate_chapters(part: str, headings: list[dict], statements: list[dict],
                       start: int, end: int, chapter_at) -> None:
    """Verify the chapter list and where each numbered statement appears.

    The leading digit in a statement number must match its chapter. That
    independent check lets this parser avoid the per-item overrides in aasld.py.
    """
    chapters = _CHAPTERS[part]
    counts: dict[str, int] = {}
    for h in headings:
        counts[h['title']] = counts.get(h['title'], 0) + 1
    line_of = {h['title']: h['line'] for h in headings}

    for num, title in chapters:
        if counts.get(title, 0) != 1:
            raise ValueError(
                f"APAC_NAFLD/{part}: chapter {num} {title!r} resolves to "
                f"{counts.get(title, 0)} headings, expected exactly 1")
    lines_ = [line_of[t] for _, t in chapters]
    if lines_ != sorted(lines_) or len(set(lines_)) != len(lines_):
        raise ValueError(f"APAC_NAFLD/{part}: chapters are not in document order: "
                         f"{[(t, line_of[t] + 1) for _, t in chapters]}")
    nums = [n for n, _ in chapters]
    if nums != list(range(nums[0], nums[0] + len(nums))):
        raise ValueError(f"APAC_NAFLD/{part}: chapter numbers are not contiguous: {nums}")

    if not statements:
        raise ValueError(f"APAC_NAFLD/{part}: no numbered statements found in "
                         f"L{start + 1}-L{end}; the block scanner is broken")

    seen: set[str] = set()
    per_chapter: dict[int, list[int]] = {}
    for s in statements:
        lead, idx = (int(x) for x in s['num'].split('.'))
        title = chapter_at(s['line'])
        printed = next(n for n, t in chapters if t == title)
        if lead != printed:
            raise ValueError(
                f"APAC_NAFLD/{part}: statement {s['num']} at L{s['line'] + 1} is printed "
                f"in chapter {printed} {title!r}, but its number says chapter {lead}; "
                f"the chapter map and the source no longer agree")
        if s['num'] in seen:
            raise ValueError(f"APAC_NAFLD/{part}: duplicate statement number {s['num']}")
        seen.add(s['num'])
        per_chapter.setdefault(lead, []).append(idx)
        if not _GRADE_RE.search(s['text']):
            raise ValueError(
                f"APAC_NAFLD/{part}: statement {s['num']} at L{s['line'] + 1} carries no "
                f"(A1)-style grade tag; a page-break continuation was probably missed")
    for lead, idxs in per_chapter.items():
        if idxs != list(range(1, len(idxs) + 1)):
            raise ValueError(
                f"APAC_NAFLD/{part}: chapter {lead} statements are numbered {idxs}, "
                f"expected 1..{len(idxs)}")


# ── node construction ───────────────────────────────────────────────────────
def _make_parent(text: str, filename: str, section_title: str,
                 rec_number: str | None, node_kind: str,
                 grade: re.Match | None = None) -> dict:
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
            # Part 1 Table 1: the LETTER is quality of evidence, the DIGIT is
            # strength of recommendation. KDIGO writes this the other way round.
            'class_of_recommendation': grade.group('cor') if grade else None,
            'evidence_grade': grade.group('ev') if grade else None,
            'grade_raw': (grade.group('ev') + grade.group('cor')) if grade else None,
            'grading_system': _GRADING_SYSTEM if grade else None,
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
    part = _pick_part(headings)
    chapters = _CHAPTERS[part]
    start, end = _body_window(headings, chapters)

    line_of = {h['title']: h['line'] for h in headings}
    chapter_lines = [(line_of[t], t) for _, t in chapters]

    def chapter_at(line: int) -> str:
        """The chapter a source line belongs to -- the last chapter heading at or
        before it. Subheadings are not consulted: markdown depth does not track
        the hierarchy in these files."""
        title = chapter_lines[0][1]
        for ln, t in chapter_lines:
            if ln <= line:
                title = t
        return title

    statements = _scan_statements(lines, start, end)
    _validate_chapters(part, headings, statements, start, end, chapter_at)

    rec_spans = _statement_spans(lines, statements, start)
    tables = _scan_tables(lines, start, end)
    table_spans = [(t['start'], t['last']) for t in tables]
    excluded = rec_spans + table_spans
    cited = _cite_chapters(lines, start, end, excluded, chapter_at)

    def blocked(i: int) -> bool:
        return any(lo <= i <= hi for lo, hi in excluded)

    # (chapter line, source line, node). Sorting on the chapter first keeps a
    # table with the chapter that cites it even when the page break printed it in
    # the next one; within a chapter everything stays in document order, so the
    # explorer renders the statements after the prose that supports them.
    entries: list[tuple[int, int, dict]] = []

    inside = [h for h in headings if start <= h['line'] < end
              and not _REC_LABEL_RE.match(lines[h['line']])
              and not blocked(h['line'])]
    for k, h in enumerate(inside):
        stop = inside[k + 1]['line'] if k + 1 < len(inside) else end
        body = [lines[j].strip() for j in range(h['line'] + 1, stop)
                if not _is_blank(lines[j]) and not blocked(j)]
        if not body:
            continue
        chapter = chapter_at(h['line'])
        # The subheading would otherwise be lost, since section_title is the
        # chapter for every node in the chapter.
        head = [] if h['title'] == chapter else [h['title']]
        node = _make_parent("\n".join(head + body), filename, chapter, None, "practice_point")
        entries.append((line_of[chapter], h['line'], node))

    for s in statements:
        grade = _GRADE_RE.search(s['text'])
        chapter = chapter_at(s['line'])
        node = _make_parent(s['text'], filename, chapter, s['num'], "recommendation", grade)
        entries.append((line_of[chapter], s['line'], node))

    for t in tables:
        chapter = cited.get(t['key']) or chapter_at(t['start'])
        node = _make_parent(t['text'], filename, chapter, None, "practice_point")
        entries.append((line_of[chapter], t['start'], node))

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
        # Only token-chunk a genuinely oversized node. A short statement keeps its
        # full verbatim text and gets NO lone duplicate child (that lone-child ==
        # parent was the 99% duplicate-node defect).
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
    parser = io_utils.build_arg_parser("Asia-Pacific Working Party NAFLD 2017 chunking pipeline")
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
