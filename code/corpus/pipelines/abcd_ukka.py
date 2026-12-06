"""ABCD / UK Kidney Association joint guidelines chunking pipeline.

Parses boxed recommendation sections containing numbered/bulleted items and
sub-items with trailing GRADE tags, attaching surrounding topic headings and
narrative prose as context nodes.

Usage:
    python -m pipelines.abcd_ukka [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import bisect
import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ABCD_UKKA"
TEMPLATE = "abcd_ukka"
GRADING_SYSTEM = "ABCD_UKKA_GRADE"

PP_MIN_CHARS = 120       # below this a narrative segment is a stub, not a practice point

# ── document skeleton ───────────────────────────────────────────────────────
_HEADING_RE = re.compile(r'(?m)^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*$')
# A bare "Recommendations" heading labels the block, it does not name a section --
# section_title must resolve past it to the enclosing topic heading.
_RECHEAD_RE = re.compile(r'(?i)^\s*Recommendations?\s*$')
# "## Insulin Therapy in People With CKD Recommendations": the extractor welded the
# label onto the topic. Two guards keep this from eating ordinary headings that
# merely end in the word. The label must be CAPITALISED (no IGNORECASE here) --
# "#### Evidence grades for the recommendations" is the lipid guideline's grading
# legend, and its lowercase "recommendations" is a grammatical object, not a label.
# And the title may not end in an article or preposition, which is what a heading
# reads like when the word is part of its sentence rather than appended to it.
# The title may end on an acronym ("... in People With CKD Recommendations"), so the
# trailing class has to admit capitals -- this pattern is deliberately not IGNORECASE.
_WELDED_RECHEAD_RE = re.compile(r'^(?P<title>.+?[A-Za-z0-9)])\s+Recommendations?\s*$')
_WELDED_REJECT_RE = re.compile(
    r'(?i)\b(?:the|of|for|on|in|to|and|these|those|all|our|its|their|'
    r'summary|list|table|overview|index)$')

# Front matter differs per document; fall back to the first level-2 heading.
_BODY_START_OVERRIDES = (
    (re.compile(r'lipid full guideline', re.I),
     re.compile(r'(?m)^#{2,4}\s+Summary of changes\s*$', re.I)),
    (re.compile(r'tiered approach', re.I),
     re.compile(r'(?m)^##\s+1\s*\|\s*INTRODUCTION\s*$', re.I)),
)
_FIRST_SECTION_RE = re.compile(r'(?m)^##\s+\S')
_STOP_RE = re.compile(
    r'(?mi)^#{1,6}\s+(?:References|Acknowledgements?|Affiliations|Conflict of interest'
    r'|Disclosures?|Author contributions?|Funding|Supplementary)\b')

# ── grading ─────────────────────────────────────────────────────────────────
_GRADE_RE = re.compile(r'\(\s*Grade\s+([12])\s*([A-D])\s*\)')
_EXPERT_RE = re.compile(r'\(\s*expert opinion[^)]*\)', re.IGNORECASE)
_STRENGTH = {"1": "strong", "2": "weak"}          # the doc's own legend, lipid line 273

# ── items inside a recommendation block ─────────────────────────────────────
# level 0 = numbered ("1", "1.", "2)"), level 1 = lettered or bulleted sub-item.
_NUM_ITEM_RE = re.compile(r'(?m)^[ \t]*(\d{1,2})[.)]?[ \t]+(?=\S)')
_SUB_ITEM_RE = re.compile(r'(?m)^[ \t]*(?:[a-z][.)]|[-*•·◦‣▪⁃])[ \t]+(?=\S)')

# ── layout noise ────────────────────────────────────────────────────────────
_LAYOUT_RE = re.compile(
    r'^(?:<!--'
    r'|\|'
    r'|!\['
    r'|```'
    r'|NON-TEXT:'
    r'|(?:Table|Figure|Fig|Box|Central\s+Illustration|Supplementary)\s*\d'
    r'|(?:Data|Adapted|Reprinted|Modified)\s+(?:are\s+)?from\b'
    r'|\(Continued'
    r')', re.IGNORECASE)
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_BLANKS_RE = re.compile(r'\n{3,}')
# Table footnote glossaries: "CKD, chronic kidney disease; HbA1c, glycated hemoglobin; ..."
_ABBREV_RE = re.compile(r'^(?:[A-Za-z0-9()\-/ ]{1,28},\s+[^;]{2,70};\s*){2,}')

_TERMINAL_PUNCT_RE = re.compile(r'[.!?)\]%]["”’]?$')

_STOPWORDS = {
    'a', 'an', 'and', 'as', 'at', 'but', 'by', 'for', 'from', 'in', 'into', 'of', 'on',
    'or', 'per', 'the', 'to', 'via', 'vs', 'with', 'who', 'that', 'this', 'these',
}


# ── lost-heading recovery ───────────────────────────────────────────────────
def _looks_like_heading(line: str) -> bool:
    """Recognize title-case headings that lost their Markdown marker.

    Prose broken across columns can also be short, unpunctuated, and set
    apart by blank lines. The title-case check distinguishes the two.
    """
    s = line.strip()
    if not s or len(s) > 130:
        return False
    if s[0] in '#|<`!*->•' or 'http' in s:
        return False
    if _TERMINAL_PUNCT_RE.search(s) or s[-1] in '.!?:;,':
        return False
    if _LAYOUT_RE.match(s):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", s)
    core = [w for w in words if w.lower() not in _STOPWORDS]
    if len(core) < 2:
        return False
    return sum(1 for w in core if w[0].isupper()) / len(core) >= 0.7


def _promote_headings(text: str) -> tuple[str, int]:
    """Restore orphaned headings in the document body.

    Only scan the body because title-case author lines can also match. Skip
    fenced blocks for the same reason. The verification expects two restored
    headings in Hyperglycemia and zero in the other two files. Return the
    updated text and the number of headings restored.
    """
    lines = text.split('\n')
    out: list[str] = []
    promoted = 0
    fenced = False
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith('```'):
            fenced = not fenced
            out.append(ln)
            continue
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        nxt = next((l.strip() for l in lines[i + 1:] if l.strip()), '')
        if (not fenced and prev_blank and next_blank and nxt[:1].isupper()
                and _looks_like_heading(ln)):
            out.append('#### ' + ln.strip())
            promoted += 1
        else:
            out.append(ln)
    return '\n'.join(out), promoted


# ── body scoping ────────────────────────────────────────────────────────────
def _body_span(text: str, filename: str) -> tuple[int, int]:
    start = 0
    for name_re, start_re in _BODY_START_OVERRIDES:
        if name_re.search(filename):
            m = start_re.search(text)
            if m:
                start = m.start()
            break
    else:
        m = _FIRST_SECTION_RE.search(text)
        if m:
            start = m.start()
    stop = _STOP_RE.search(text, start)
    return start, stop.start() if stop else len(text)


def prepare_body(text: str, filename: str) -> tuple[str, int]:
    """The parseable body, with orphaned headings restored. Scoping comes FIRST:
    heading promotion must never see the front matter."""
    start, end = _body_span(text, filename)
    return _promote_headings(text[start:end])


class _Doc:
    """Heading index over the document body, shared by the section-title lookup
    and the block/zone boundary logic."""

    def __init__(self, body: str):
        self.body = body
        self.headings = [(m.start(), m.end(), m.group('title'))
                         for m in _HEADING_RE.finditer(body)]
        self._starts = [h[0] for h in self.headings]

    def next_heading(self, pos: int) -> int:
        i = bisect.bisect_right(self._starts, pos)
        return self._starts[i] if i < len(self._starts) else len(self.body)

    def topic_heading(self, pos: int) -> tuple[int, str] | None:
        """(offset, title) of the nearest enclosing heading that names a topic
        rather than labelling a recommendation block."""
        i = bisect.bisect_right(self._starts, pos) - 1
        while i >= 0:
            title = self.headings[i][2].strip()
            if not _RECHEAD_RE.match(title) and _block_label(title) is None:
                return self.headings[i][0], title
            i -= 1
        return None

    def section_title(self, pos: int) -> str | None:
        found = self.topic_heading(pos)
        return found[1] if found else None

    def heading_title_at(self, start: int) -> str | None:
        i = bisect.bisect_left(self._starts, start)
        return self.headings[i][2].strip() if i < len(self.headings) and self._starts[i] == start else None


def _block_label(title: str) -> str | None:
    """The topic a welded block heading carries, or None if it is not one."""
    m = _WELDED_RECHEAD_RE.match(title.strip())
    if not m:
        return None
    head = m.group('title').strip()
    if _WELDED_REJECT_RE.search(head) or len(head) < 4:
        return None
    return head


# ── recommendation blocks ───────────────────────────────────────────────────
def _find_blocks(doc: _Doc) -> list[dict]:
    """Every span under an exact "Recommendation(s)" heading, in document order.

    A block ends at the NEXT heading of any level -- which is why the lost-heading
    promotion has to happen first: without it, block 4 of the Hyperglycemia file
    runs on through the whole GLP-1 narrative."""
    blocks = []
    for start, end, title in doc.headings:
        t = title.strip()
        welded = _block_label(t)
        if not _RECHEAD_RE.match(t) and welded is None:
            continue
        topic = doc.topic_heading(start)
        blocks.append({
            'head': start,          # the "#### Recommendations" line itself
            'start': end,           # first character of the block body
            'end': doc.next_heading(start),
            'topic_start': topic[0] if topic else 0,
            'section_title': welded or (topic[1] if topic else None),
        })
    for b in blocks:
        b['leads'] = _leads_section(doc, b)
    return blocks


def _leads_section(doc: _Doc, block: dict) -> bool:
    """Check whether the recommendations come before the section's narrative.

    When only whitespace separates the topic heading and the box, the narrative
    follows the box. Otherwise the narrative precedes it. A heading that
    combines a topic and a box label starts its own topic with an empty zone.
    """
    line_end = doc.body.find('\n', block['topic_start'])
    if line_end == -1 or line_end >= block['head']:
        return True
    return not _clean_prose(doc.body[line_end:block['head']]).strip()


def _split_items(block_text: str) -> list[dict]:
    """Return the marked items and their nesting levels.

    Skip any preamble before the first marker so it cannot be joined to item 1.
    """
    marks = sorted(
        [(m.start(), 0) for m in _NUM_ITEM_RE.finditer(block_text)]
        + [(m.start(), 1) for m in _SUB_ITEM_RE.finditer(block_text)])
    if not marks:
        return []
    chunks = []
    for i, (pos, level) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(block_text)
        chunks.append({'text': block_text[pos:end], 'level': level})
    return chunks


def _clean_item(chunk: str) -> str:
    """Strip layout lines and collapse blank lines in a statement.

    A caption ends a statement that is already complete. If the statement is
    still open, skip the caption so text across a page break can rejoin.
    """
    out: list[str] = []
    fenced = False
    for raw in chunk.split('\n'):
        s = raw.strip()
        if not s:
            continue
        if s.startswith('```'):
            fenced = not fenced
            continue
        if fenced:
            continue
        if _LAYOUT_RE.match(s) or _ABBREV_RE.match(s):
            if not _is_unterminated(' '.join(out)):
                break
            continue
        out.append(s)
    return ' '.join(out).strip()


def _is_unterminated(text: str) -> bool:
    """A statement still waiting for the clause that grades it."""
    t = text.rstrip()
    if not t:
        return True
    if t[-1] in ':,;':
        return True
    return not (_GRADE_RE.search(t) or _EXPERT_RE.search(t))


def _block_items(block_text: str) -> list[str]:
    """Recommendation statements in one block, applying the terminated-item rule."""
    chunks = _split_items(block_text)
    if not chunks:
        # No marker anywhere: the whole block is one recommendation (lipid section 8).
        whole = _clean_item(block_text)
        return [whole] if whole else []

    items: list[str] = []
    i = 0
    while i < len(chunks):
        cur = _clean_item(chunks[i]['text'])
        level = chunks[i]['level']
        i += 1
        # An unfinished item includes every sub-item at the next marker level.
        if cur and _is_unterminated(cur) and i < len(chunks) and chunks[i]['level'] > level:
            sub = chunks[i]['level']
            while i < len(chunks) and chunks[i]['level'] == sub:
                nxt = _clean_item(chunks[i]['text'])
                if nxt:
                    cur = f"{cur} {nxt}".strip()
                i += 1
        if cur:
            items.append(cur)
    return items


def _parse_grade(text: str) -> tuple[str | None, str | None, str | None, str | None]:
    """(class_of_recommendation, evidence_grade, grade_raw, grading_system).

    Several tags mean an absorbed sub-item list, so the WEAKEST wins -- ("2","D")
    sorts above ("1","A") -- and grade_raw keeps every tag in document order."""
    tags = [(m.start(), m.group(0), m.group(1), m.group(2)) for m in _GRADE_RE.finditer(text)]
    experts = [(m.start(), m.group(0), None, None) for m in _EXPERT_RE.finditer(text)]
    if not tags and not experts:
        return None, None, None, None
    raw = '+'.join(t[1] for t in sorted(tags + experts))
    if not tags:
        # Deliberately ungraded: "(expert opinion, no high-grade evidence)".
        return 'expert_opinion', None, raw, GRADING_SYSTEM
    weakest = max(tags, key=lambda t: (t[2], t[3]))
    return _STRENGTH[weakest[2]], weakest[3], raw, GRADING_SYSTEM


# ── practice-point zones ────────────────────────────────────────────────────
def _reflow(prose: str) -> str:
    """Rejoin a two-column page's shredded clauses.

    Grounding is measured on [a-z0-9]+ 5-grams, so joining across the line breaks
    the extractor inserted cannot move containment."""
    paras = [p.strip() for p in re.split(r'\n\s*\n', prose) if p.strip()]
    out: list[str] = []
    for p in paras:
        if (out and not _TERMINAL_PUNCT_RE.search(out[-1]) and p[:1].islower()):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return '\n\n'.join(out)


def _clean_prose(block: str) -> str:
    """Clean the prose used for practice points.

    Remove images, page comments, NON-TEXT lines, and abbreviation glossaries.
    Rejoin text split across columns and keep Markdown tables as content.
    """
    s = _NONTEXT_RE.sub('', _PAGE_RE.sub('', _IMG_RE.sub('', block)))
    s = '\n'.join('' if _ABBREV_RE.match(ln.strip()) else ln for ln in s.split('\n'))
    return _reflow(_BLANKS_RE.sub('\n\n', s).strip())


def _zone_segments(doc: _Doc, start: int, end: int) -> list[tuple[str | None, str]]:
    """Split a narrative zone at its markdown headings into (title, prose) pairs.

    A zone usually OPENS on a heading (it starts where the previous block ended,
    which is that block's next heading), so the title is resolved for every segment
    including the first -- heading_title_at returns None when a segment genuinely
    starts mid-text, which is the only case that should stay unlabelled. Resolving
    it also strips the "## " marker out of the prose."""
    if end <= start:
        return []
    segment_starts = [start] + [h for h in doc._starts if start < h < end]
    out: list[tuple[str | None, str]] = []
    for i, seg_start in enumerate(segment_starts):
        seg_end = segment_starts[i + 1] if i + 1 < len(segment_starts) else end
        title = doc.heading_title_at(seg_start)
        raw = doc.body[seg_start:seg_end]
        if title is not None:
            raw = raw.split('\n', 1)[1] if '\n' in raw else ''
        prose = _clean_prose(raw)
        if len(prose) >= PP_MIN_CHARS:
            out.append((title, prose))
    return out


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


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    """Recommendations from the blocks, practice points from everything else."""
    body, _ = prepare_body(text, filename)
    doc = _Doc(body)

    blocks = _find_blocks(doc)
    nodes: list[dict] = []

    def emit_zone(start: int, end: int, owner: dict | None) -> None:
        """Group narrative segments with the recommendation block in their section.

        Use the block's section_title and add the segment's own subheading to its
        text. Sections without a matching block keep their heading and stand
        alone. Leave rec_number unset because item numbering restarts in each box.
        """
        for title, prose in _zone_segments(doc, start, end):
            section = owner['section_title'] if owner else (title or doc.section_title(start))
            node_text = f"{title}\n\n{prose}" if title and title != section else prose
            nodes.append(_node('parent', node_text,
                               _metadata(filename, section, None, 'practice_point',
                                         (None, None, None, None), node_text)))

    # Document order, interleaved: a leading block's detail is emitted after its
    # recommendations, a trailing block's before them, which is where each sits in
    # the source. The explorer renders the tree in file order, so this is what puts
    # the detail next to the recommendations it explains.
    cursor = 0
    for i, block in enumerate(blocks):
        prev = blocks[i - 1] if i else None
        # A gap between two blocks can be split: the first part closes the previous
        # section (if its recommendations led), the rest opens this one (if ours trail).
        split = block['head'] if block['leads'] else max(cursor, block['topic_start'])
        emit_zone(cursor, split, prev if (prev and prev['leads']) else None)
        emit_zone(split, block['head'], None if block['leads'] else block)

        block_no = i + 1
        for item_no, statement in enumerate(
                _block_items(doc.body[block['start']:block['end']]), start=1):
            nodes.append(_node('parent', statement,
                               _metadata(filename, block['section_title'],
                                         f"{block_no}.{item_no}", 'recommendation',
                                         _parse_grade(statement), statement)))
        cursor = block['end']

    last = blocks[-1] if blocks else None
    emit_zone(cursor, len(doc.body), last if (last and last['leads']) else None)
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
    parser = io_utils.build_arg_parser("ABCD / UK Kidney Association chunking pipeline")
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
