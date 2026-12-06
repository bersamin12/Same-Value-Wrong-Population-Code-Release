"""ADA (American Diabetes Association) Standards of Care chunking pipeline.

Extracts numbered recommendation statements (e.g. N.N / N.Na) with trailing
evidence grades from recommendation boxes and tables, preserving section hierarchy
and capturing narrative text as context nodes.

Usage:
    python -m pipelines.ada [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import bisect
import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ADA"
TEMPLATE = "ada"

# ── document skeleton ───────────────────────────────────────────────────────
# "# 1. Improving Care and Promoting Health in Populations: Standards of Care in
# Diabetes, 2025" (the year follows a dash). The dash after "Diabetes" is not matched:
# chapter 8 uses an en dash where every other chapter uses an em dash.
_CHAPTER_RE = re.compile(
    r'(?m)^#\s+(?P<num>\d{1,2})\.\s+(?P<title>.+?):\s*Standards of Care in Diabetes', re.IGNORECASE)
_REFERENCES_RE = re.compile(r'(?m)^#{1,6}\s+References\s*$', re.IGNORECASE)
_HEADING_RE = re.compile(r'(?m)^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*$')
# A bare "Recommendations" heading labels the box, it does not name a section --
# section_title must resolve past it to the enclosing subsection.
_RECHEAD_RE = re.compile(r'(?i)^\s*Recommendations?\s*$')

# ── recommendation anchors ──────────────────────────────────────────────────
# "N.N" / "N.Na", accepted at a line start, inside a table cell, after sentence
# punctuation, or after a bare grade letter (the glued-on case). The lookahead
# requires the statement to open with a capital / quote / paren.
_ANCHOR_RE = re.compile(
    r'(?:^|(?<=\|\s)|(?<=[.,;:)\]]\s)|(?<=[A-E]\s))'
    r'(?P<num>\d{1,2}\.\d{1,2}[a-z]?)\s+(?=[A-Z“"(])', re.MULTILINE)

# ── grades ──────────────────────────────────────────────────────────────────
# An isolated A/B/C/E token. Bounded on both sides against letters AND digits so
# it never fires inside "A1C", "vitamin B12" or a reference marker.
_GRADE_RE = re.compile(r'(?<![A-Za-z0-9])([ABCE])(?![A-Za-z0-9])')
# The statement-terminating grade: sentence end, the letter, an optional citation
# "(104)" / "(12,13)", then end-of-text or the start of something new.
_TERMINAL_GRADE_RE = re.compile(
    r'(?<=[.!?])\s+([ABCE])(?![A-Za-z0-9])\s*(?:\((?:\d[\d,;–—\- ]*)\))?\s*(?=$|[A-Z“"(\-•●])')
_BULLET_RE = re.compile(r'(?m)^\s*[-•●*·]\s+\S')
_HEADING_MARK_RE = re.compile(r'^#{1,6}\s*')
# Numbered list items can be spliced in from a table at a page break.
# A continuation that starts with a measurement has no list punctuation.
_LIST_ITEM_RE = re.compile(r'^\d{1,2}[.)]\s+[A-Z]')

# ── layout injected INTO a statement ────────────────────────────────────────
# A statement broken across a page/column boundary has the intervening figure,
# table, mermaid flowchart or caption spliced between its two halves (11 of 566
# statements; 2.2a gets all of Table 2.3, 9.7 a whole mermaid flowchart). These
# lines are dropped from the statement text and the two prose halves rejoined.
_LAYOUT_LINE_RE = re.compile(
    r'^(?:<!--'                                              # page markers / comments
    r'|\|'                                                   # markdown table rows
    r'|!\['                                                  # images
    r'|(?:Table|Figure|Central\s+Illustration|Supplementary)\s+\d'   # captions
    r'|(?:Data|Adapted|Reprinted|Modified)\s+(?:are\s+)?from\b'      # figure credits
    r'|NON-TEXT:'
    r'|American\s+Diabetes\s+Association\s+Professional\s+Practice\s+Committee'   # running head
    r'|Diabetes\s+Care\s+(?:Volume|\d))', re.IGNORECASE)
# In 11.4a the running head appears inside the measurement line.
_RUNNING_HEAD_RE = re.compile(
    r'\s*American\s+Diabetes\s+Association\s+Professional\s+Practice\s+Committee\s*[*†‡]?')

# ── noise stripped from practice-point prose (tables deliberately kept) ─────
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_BLANKS_RE = re.compile(r'\n{3,}')

PP_MIN_CHARS = 120       # below this a narrative segment is a stub, not a practice point


def _num_key(num: str) -> tuple[int, int, str]:
    """Sort/compare key for a rec number: '10.42c' -> (10, 42, 'c')."""
    m = re.match(r'(\d+)\.(\d+)([a-z]?)$', num)
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (0, 0, '')


def _statement_end_by_grade(chunk: str) -> int:
    """Find the statement end using its evidence grade.

    Prefer a sentence-ending grade. Otherwise inspect the first paragraph.
    Use its last grade, extending to the sentence end if text continues
    after the grade, or keep the full paragraph if there is no grade.
    """
    m = _TERMINAL_GRADE_RE.search(chunk)
    if m:
        return m.end()

    para_break = re.search(r'\n\s*\n', chunk)
    para = chunk[:para_break.start()] if para_break else chunk
    grades = list(_GRADE_RE.finditer(para))
    if not grades:
        return len(para)

    end = grades[-1].end()
    # Continue to the sentence end when the grade is followed by more of the clause.
    if re.match(r'\s*[a-z(]', para[end:]):
        tail = re.search(r'\.\s', para[end:])
        end = end + tail.end() if tail else len(para)
    return end


def _extend_over_bullets(chunk: str, end: int) -> int:
    """Include the contiguous bullet list introduced by a colon at the end of the statement."""
    if not chunk[:end].rstrip().endswith(':'):
        return end
    pos = end
    while True:
        m = _BULLET_RE.search(chunk, pos)
        if not m or chunk[pos:m.start()].strip():   # only whitespace may separate bullets
            break
        line_end = chunk.find('\n', m.start())
        pos = len(chunk) if line_end == -1 else line_end + 1
    return max(end, pos)


def _cut_statement(chunk: str) -> int:
    """Find the end of the recommendation in chunk.

    A colon can introduce a list with grades on individual bullets. Include
    the list when it starts before the grade-based cut so the first graded
    bullet does not end the statement early. Later lists belong to the narrative.
    """
    end = _statement_end_by_grade(chunk)
    first_bullet = _BULLET_RE.search(chunk)
    if (first_bullet and first_bullet.start() < end
            and chunk[:first_bullet.start()].rstrip().endswith(':')):
        return _extend_over_bullets(chunk, first_bullet.start())
    return _extend_over_bullets(chunk, end)


_TRAILING_GRADE_RE = re.compile(r'\s*[ABCE](?:\s*\((?:\d[\d,;–—\- ]*)\))?\s*$')


def _is_unterminated(text: str) -> bool:
    """Check whether the statement is mid-sentence or introduces a list.

    Strip a trailing evidence letter and its citation before checking punctuation.
    """
    t = _TRAILING_GRADE_RE.sub('', text.rstrip()).rstrip()
    return t.endswith(':') or not re.search(r'[.!?]["”’)]?$', t)


def _clean_statement(span: str) -> str:
    """Remove page-break layout from a statement while keeping its anchor and bullets.

    For a statement split mid-sentence, keep lines that look like continuations.
    A lowercase letter, quote, parenthesis, digit, or symbol can start one.
    This lets the two halves rejoin around a caption or running head.
    """
    lines = span.split('\n')
    kept = [lines[0].strip()]
    in_fence = False
    in_list = False
    for line in lines[1:]:
        s = line.strip()
        if not s:
            continue
        if s.startswith('```'):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        # The converter can turn a continuation into a heading (7.14).
        # Strip the marker before checking the line's text.
        s = _HEADING_MARK_RE.sub('', s)
        if not s or _LAYOUT_LINE_RE.match(s) or _LIST_ITEM_RE.match(s):
            continue
        joined = ' '.join(kept).rstrip()
        if _BULLET_RE.match(s):
            # Bullets belong to the statement only once it has introduced them
            # with ':' (4.3, whose eight bullets each carry their own grade)
            # `in_list` then carries through the rest of the list, since only the
            # FIRST bullet is preceded by the colon. An injected table's bullets
            # (Table 2.5's risk factors) never open with one and are dropped.
            if in_list or joined.endswith(':'):
                in_list = True
                kept.append(s)
            continue
        in_list = False
        if _is_unterminated(joined) and s[0].isupper():
            continue
        kept.append(s)
    return ' '.join(_RUNNING_HEAD_RE.sub(' ', ' '.join(kept)).split())


def _statement_limit(doc: _Doc, pos: int, hard_limit: int) -> tuple[int, bool]:
    """(limit, extended). A statement normally stops at the next markdown heading.
    When the extractor breaks one across a page it can leave a heading INSIDE it --
    2.14 is cut by a "### Table 2.5 ..." heading and resumes 30 lines later, 7.14 by
    a heading that IS its own continuation. So while the text so far stops
    mid-sentence, keep going to the following heading. Bounded by the next
    recommendation anchor and the chapter's References, which are never crossed."""
    limit = min(doc.next_heading(pos), hard_limit)
    extended = False
    for _ in range(4):          # bounded, so a malformed region can't run away
        if limit >= hard_limit:
            break
        chunk = doc.body[pos:limit]
        # Judge the STATEMENT candidate, not the whole chunk: the trailing prose
        # of an ordinary chunk is narrative, and letting it decide would send
        # every statement hunting past its heading.
        if not _is_unterminated(_clean_statement(chunk[:_cut_statement(chunk)])):
            break
        limit = min(doc.next_heading(limit), hard_limit)
        extended = True
    return limit, extended


def _clean_prose(block: str) -> str:
    """Remove images, page markers, and NON-TEXT lines. Keep tables and collapse blank lines."""
    s = _NONTEXT_RE.sub('', _PAGE_RE.sub('', _IMG_RE.sub('', block)))
    return _BLANKS_RE.sub('\n\n', s).strip()


class _Doc:
    """Heading index over the document body, shared by the section-title lookup
    and the box/zone boundary logic."""

    def __init__(self, body: str):
        self.body = body
        self.headings = [(m.start(), m.end(), m.group('title'))
                         for m in _HEADING_RE.finditer(body)]
        self._starts = [h[0] for h in self.headings]

    def next_heading(self, pos: int) -> int:
        i = bisect.bisect_right(self._starts, pos)
        return self._starts[i] if i < len(self._starts) else len(self.body)

    def enclosing_heading_start(self, pos: int) -> int | None:
        """Start offset of the heading a position sits under, skipping the box's
        own bare 'Recommendations' label."""
        i = bisect.bisect_right(self._starts, pos) - 1
        while i >= 0:
            if not _RECHEAD_RE.match(self.headings[i][2]):
                return self.headings[i][0]
            i -= 1
        return None

    def section_title(self, pos: int) -> str | None:
        i = bisect.bisect_right(self._starts, pos) - 1
        while i >= 0:
            if not _RECHEAD_RE.match(self.headings[i][2]):
                return self.headings[i][2].strip()
            i -= 1
        return None

    def heading_title_at(self, start: int) -> str | None:
        i = bisect.bisect_left(self._starts, start)
        return self.headings[i][2].strip() if i < len(self.headings) and self._starts[i] == start else None


def _find_recommendations(doc: _Doc) -> list[dict]:
    """Return accepted anchors and statements in document order.

    Check numbering within each chapter and stop searching at its References list.
    """
    body = doc.body
    chapters = [(m.start(), int(m.group('num'))) for m in _CHAPTER_RE.finditer(body)]
    found: list[dict] = []

    for i, (start, chapter_num) in enumerate(chapters):
        chapter_end = chapters[i + 1][0] if i + 1 < len(chapters) else len(body)
        refs = _REFERENCES_RE.search(body, start, chapter_end)
        if refs:
            chapter_end = refs.start()

        last_key = None
        for m in _ANCHOR_RE.finditer(body, start, chapter_end):
            num = m.group('num')
            key = _num_key(num)
            if key[0] != chapter_num:              # cross-chapter reference
                continue
            if last_key is not None and key <= last_key:   # back-reference / repeat
                continue
            last_key = key
            found.append({'pos': m.start(), 'num': num, 'chapter_end': chapter_end})

    for i, rec in enumerate(found):
        next_anchor = found[i + 1]['pos'] if i + 1 < len(found) else len(body)
        limit, extended = _statement_limit(doc, rec['pos'], min(next_anchor, rec['chapter_end']))
        chunk = body[rec['pos']:limit]
        if extended:
            # The statement swallowed an injected block; grade-cut the CLEANED
            # text (a grade letter inside the injected table must not end it) and
            # start the narrative zone after the whole span.
            cleaned = _clean_statement(chunk)
            rec['statement'] = cleaned[:_cut_statement(cleaned)].strip()
            rec['end'] = limit
        else:
            # `end` stays in raw-body coordinates (the narrative zone starts
            # there, mid-line when a statement runs on into prose).
            stmt_end = _cut_statement(chunk)
            rec['statement'] = _clean_statement(chunk[:stmt_end])
            rec['end'] = rec['pos'] + stmt_end
        rec['section_title'] = doc.section_title(rec['pos'])
    return found


def _group_boxes(doc: _Doc, recs: list[dict]) -> list[list[dict]]:
    """Consecutive anchors with no markdown heading between them form one box."""
    if not recs:
        return []
    boxes = [[recs[0]]]
    for prev, cur in zip(recs, recs[1:]):
        if doc.next_heading(prev['pos']) < cur['pos']:
            boxes.append([cur])
        else:
            boxes[-1].append(cur)
    return boxes


def _zone_bounds(doc: _Doc, box: list[dict], next_box: list[dict] | None) -> tuple[int, int]:
    """The narrative zone below a box: from the end of its last statement to the
    ENCLOSING heading of the next box (so prose printed under a new subsection
    heading binds forwards to that box, not backwards to this one), capped at the
    chapter's References list."""
    start = box[-1]['end']
    end = box[-1]['chapter_end']
    if next_box is not None:
        nxt = doc.enclosing_heading_start(next_box[0]['pos'])
        if nxt is None or nxt <= start:
            nxt = next_box[0]['pos']
        end = min(end, nxt)
    return start, max(start, end)


def _zone_segments(doc: _Doc, start: int, end: int) -> list[tuple[str | None, str]]:
    """Split a narrative zone at its markdown headings into (title, prose) pairs.
    The prose before the first heading is an unlabelled (None) segment."""
    segment_starts = [start] + [h for h in doc._starts if start < h < end]
    out: list[tuple[str | None, str]] = []
    for i, seg_start in enumerate(segment_starts):
        seg_end = segment_starts[i + 1] if i + 1 < len(segment_starts) else end
        title = doc.heading_title_at(seg_start) if i else None
        raw = doc.body[seg_start:seg_end]
        if title is not None:
            raw = raw.split('\n', 1)[1] if '\n' in raw else ''
        prose = _clean_prose(raw)
        if len(prose) >= PP_MIN_CHARS:
            out.append((title, prose))
    return out


def _metadata(filename: str, section_title: str | None, rec_number: str | None, node_kind: str,
              grade: str | None, grade_raw: str | None, text: str, parent_id: str | None) -> dict:
    return {
        'source_document': filename,
        'organization': ORGANIZATION,
        'template': TEMPLATE,
        'section_title': section_title,
        'rec_number': rec_number,
        'node_kind': node_kind,
        'class_of_recommendation': None,      # ADA grades evidence, not recommendation strength
        'evidence_grade': grade,
        'grade_raw': grade_raw,
        'grading_system': 'ADA_evidence' if grade else None,
        'char_count': len(text),
        'token_count': None,
        'parent_id': parent_id,
        'chunk_index': None,
        'oversized': None,
        'dedup_status': 'n/a',
    }


def _node(node_type: str, text: str, meta: dict) -> dict:
    return {'node_id': str(uuid.uuid4()), 'node_type': node_type, 'text': text, 'metadata': meta}


def _parse_grade(statement: str) -> tuple[str | None, str | None]:
    """Use the last evidence letter as the grade.

    Keep every letter in grade_raw when the statement grades several clauses.
    """
    letters = [m.group(1) for m in _GRADE_RE.finditer(statement)]
    if not letters:
        return None, None
    _, grade, raw = grading.parse_ada_grade(letters[-1])
    if not grade:
        return None, None
    return grade, '+'.join(letters) if len(letters) > 1 else raw


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    """Recommendations from the boxes, practice points from the narrative below."""
    first_chapter = _CHAPTER_RE.search(text)
    if not first_chapter:
        return []
    offset = first_chapter.start()
    doc = _Doc(text[offset:])

    recs = _find_recommendations(doc)
    boxes = _group_boxes(doc, recs)

    nodes: list[dict] = []
    for i, box in enumerate(boxes):
        rec_nodes = []
        for rec in box:
            grade, grade_raw = _parse_grade(rec['statement'])
            node = _node('parent', rec['statement'],
                         _metadata(filename, rec['section_title'], rec['num'], 'recommendation',
                                   grade, grade_raw, rec['statement'], None))
            rec_nodes.append(node)
            nodes.append(node)

        next_box = boxes[i + 1] if i + 1 < len(boxes) else None
        zone_start, zone_end = _zone_bounds(doc, box, next_box)
        # A single-recommendation box owns its narrative outright; a multi-rec box
        # does not bind prose to any one statement, so it stays section-level.
        parent = rec_nodes[0] if len(rec_nodes) == 1 else None
        for title, prose in _zone_segments(doc, zone_start, zone_end):
            meta = _metadata(filename, title or box[0]['section_title'],
                             box[0]['num'] if parent else None, 'practice_point',
                             None, None, prose, parent['node_id'] if parent else None)
            nodes.append(_node('child' if parent else 'parent', prose, meta))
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
    parser = io_utils.build_arg_parser("ADA Standards of Care chunking pipeline")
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
