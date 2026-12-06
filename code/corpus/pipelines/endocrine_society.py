"""Endocrine Society chunking pipeline.

Supports numbered inline statements and keyword-headed Recommendation blocks with
GRADE strength/certainty symbols, deduplicating summary vs. detailed body statements
and linking per-recommendation evidence sections.

Usage:
    python -m pipelines.endocrine_society [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "Endocrine_Society"
TEMPLATE = "endocrine_society"

# ── boundary anchors ────────────────────────────────────────────────────────
# Family B: "##### Recommendation 1" / "#### Recommendations 5.1" (plural form is
# used by the Hyperglycemia body copies) as a heading on its own line, or the
# same keyword inline. The trailing "$" alternative is what matches the heading
# form -- the statement then lives in the following paragraph.
_KEYWORD_ITEM_RE = re.compile(
    r'(?m)^(?:#{1,6}\s+)?\*{0,2}Recommendations?\s+'
    r'(?P<num>\d+(?:\.\d+)?[a-z]?)[.:]?\*{0,2}\s*(?:$|(?=[A-Z(]))'
)
# Family A: bare "N.N " / "N.N.N " / "N.Na " statements embedded in prose.
_BARE_ITEM_RE = re.compile(
    r'(?m)^(?P<num>\d+(?:\.\d+){1,3}[a-z]?)[.:]?\s+(?=[A-Z(])'
)

# ── supporting-text headings ────────────────────────────────────────────────
# The <num> group is optional and only present in Diagnosis of Cushing's, which
# labels each block with the rec number it documents ("## 3.4 Evidence"), incl.
# a range form ("## 3.6–3.8 Evidence").
_SUPPORT_TITLES = (
    r'Evidence\s+and\s+discussion|'
    r'Evidence\s+to\s+[Dd]ecision[^\n]*|'
    r'Evidence\s+for\s+[^\n]+|'
    r'Evidence|'
    r'Summary\s+of\s+(?:the\s+)?Evidence|'
    r'Other\s+Evidence[^\n]*|'
    r'Technical\s+[Rr]emarks?|'
    r'Remarks?(?:\s+for\s+[^\n]+)?|'
    r'Values(?:\s+and\s+preferences)?|'
    r'Benefits?\s+and\s+(?:harms?|risks?[^\n]*)|'
    r'Justification\s+for\s+the\s+Recommendations?|'
    r'Implementation\s+Considerations|'
    r'Research\s+Considerations|'
    r'Comments?'
)
# The "#{1,6}" heading marker is OPTIONAL: Lipid Management (6x), Hyperglycemia
# and Treatment of Cushing's print some of these labels as a bare line of plain
# text rather than a markdown heading -- 8 blocks corpus-wide that would
# otherwise stay welded inside the preceding recommendation. Safe because the
# label must be the ENTIRE line.
_SUPPORT_HEAD_RE = re.compile(
    r'(?m)^(?:#{1,6}\s+)?'
    r'(?:(?P<num>\d+(?:\.\d+)*(?:\s*[–—-]\s*\d+(?:\.\d+)*)?)[.:]?\s+)?'
    r'(?P<title>' + _SUPPORT_TITLES + r')\s*:?\s*$',
    re.IGNORECASE,
)
# Same vocabulary, used to reject a support heading that would otherwise look
# like a numbered chapter heading ("## 3.1 Evidence" is NOT chapter 3.1).
_SUPPORT_TITLE_ONLY_RE = re.compile(r'^(?:' + _SUPPORT_TITLES + r')\s*:?\s*$', re.IGNORECASE)

# ── section titles ──────────────────────────────────────────────────────────
_CHAPTER_HEAD_RE = re.compile(
    r'(?m)^#{1,6}\s+(?:Chapter\s+)?(?P<num>\d+(?:\.\d+)*)[.:]?\s+(?P<title>.+?)\s*$')
_QUESTION_RE = re.compile(r'(?m)^(?:#{1,6}\s+)?(?P<t>Question\s+\d+\.\s+.+?)\s*$')
_HEADING_ANY_RE = re.compile(r'(?m)^#{1,6}\s+(?P<t>.+?)\s*$')
# Headings that label guideline machinery rather than a clinical topic, so they
# must never become a section_title.
_GENERIC_HEAD_RE = re.compile(
    r'^(?:Background|Introduction|Abstract|Summary|Conclusions?|Acknowledge?ments?|'
    r'Recommendations?(?:\s+\d[\d.]*[a-z]?)?|Financial\s+Disclosures?|'
    r'Method(?:s|ology)?\s+(?:of|for)\s+[Dd]evelopment[^\n]*|References?)\s*:?\s*$',
    re.IGNORECASE,
)

_APPENDIX_RE = re.compile(
    r'(?m)^#{1,6}\s+References?\s*$'
    r'|^#{1,6}\s+Method(?:s|ology)?\s+(?:of|for)\s+[Dd]evelopment'
    r'|^#{1,6}\s+Developmental\s+Method'
    r'|^#{1,6}\s+METHOD\s+OF\s+DEVELOPMENT'
    r'|^#{1,6}\s+Financial\s+[Dd]isclosures?'
    r'|^#{1,6}\s+Acknowledge?ments?\s*$'
)

_REC_LANGUAGE_RE = re.compile(
    r'\b(we recommend|we suggest|we advise|not graded|ungraded)\b', re.IGNORECASE)

# ── noise ───────────────────────────────────────────────────────────────────
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_CODEFENCE_RE = re.compile(r'```.*?```', re.DOTALL)
_FIGCAP_RE = re.compile(
    r'^(Figure|Table|Central\s+Illustration|Supplementary)\s+\S+\s*[|.]', re.IGNORECASE)


# ── grade parsing ───────────────────────────────────────────────────────────
# OCR renders the open GRADE circle as any of these; the filled one is always ⊕.
_OPEN_SYMBOLS = 'O○0◯〇o'
# \s inside the symbol run: "(2 | ⊕ OOO)" spaces the filled circle away from the
# open ones. Whitespace is squeezed out again before the tier is counted.
_LOCAL_GRADE_RE = re.compile(
    r'\(\s*(?P<s>[12])\s*(?:\||1)?\s*'
    r'(?P<sym>[⊕' + _OPEN_SYMBOLS + r'][⊕' + _OPEN_SYMBOLS + r'\s]{1,6})\)')
# A tag with no leading strength digit (table cells, e.g. "$ \oplus\oplus O O $").
_LOCAL_CERTAINTY_ONLY_RE = re.compile(r'⊕[⊕' + _OPEN_SYMBOLS + r']{1,3}')
_UNGRADED_RE = re.compile(
    r'\(\s*Ungraded\s+(?:Good\s+Practice|best\s+practice)\s+[Ss]tatement\s*\)', re.IGNORECASE)
_STRENGTH = {"1": "strong", "2": "conditional"}
_CERTAINTY_BY_FILLED = {1: "very_low", 2: "low", 3: "moderate", 4: "high"}

_MATH_RE = re.compile(r'\$([^$]*)\$')
_LATEX_SYMBOLS = ((r'\oplus', '⊕'), (r'\bigcirc', '○'), (r'\circ', '○'), (r'\ominus', '○'))


def _delatex(text: str) -> str:
    """Turn LaTeX-escaped grade tags into their plain-symbol form so the same
    matchers work on them: "$ (1\\oplus\\oplus\\oplus O) $" -> "(1⊕⊕⊕O)". Only
    the inside of $…$ spans is touched, and only when it carries a grade symbol,
    so ordinary inline math (units, subscripts) is left alone."""
    def sub(m: re.Match) -> str:
        inner = m.group(1)
        if '\\oplus' not in inner:
            return m.group(0)
        for latex, sym in _LATEX_SYMBOLS:
            inner = inner.replace(latex, sym)
        inner = re.sub(r'\\[a-zA-Z]+', '', inner)      # drop any remaining commands
        return re.sub(r'\s+', '', inner)               # squeeze inter-symbol spaces
    return _MATH_RE.sub(sub, text)


def _certainty(symbol: str) -> str:
    """Map the number of filled GRADE circles to certainty, from 1 (very low) to 4 (high).

    Counting filled circles handles missing open circles in OCR. An all-open
    tag is treated as OCR damage to a very-low-certainty tag.
    """
    filled = symbol.count('⊕')
    if filled == 0:
        return "very_low"
    return _CERTAINTY_BY_FILLED.get(filled, "very_low")


def _parse_grade(text: str) -> tuple[str | None, str | None, str | None]:
    """(class_of_recommendation, evidence_grade, grade_raw) for an Endocrine
    Society statement. The shared parser is tried FIRST and is never modified
    the local widened matchers only run when it finds nothing. `grade_raw` is
    the normalized form when recovered through the LaTeX/OCR fallback (the
    literal source substring is not preserved in that case)."""
    cor, grade, raw = grading.parse_endocrine_grade(text)
    if raw:
        return cor, grade, raw

    normalized = _delatex(text)
    cor, grade, raw = grading.parse_endocrine_grade(normalized)
    if raw:
        return cor, grade, raw

    m = _LOCAL_GRADE_RE.search(normalized)
    if m:
        symbol = re.sub(r'\s+', '', m.group('sym'))
        return _STRENGTH.get(m.group('s')), _certainty(symbol), m.group(0)

    m = _UNGRADED_RE.search(normalized)
    if m:
        return "good_practice_statement", "ungraded", m.group(0)

    # Certainty with no strength digit -- a table cell, not a graded statement.
    m = _LOCAL_CERTAINTY_ONLY_RE.search(normalized)
    if m:
        return None, _certainty(m.group(0)), m.group(0)
    return None, None, None


# ── text helpers ────────────────────────────────────────────────────────────
def _strip_markers(s: str) -> str:
    """Drop page comments and leading markdown heading/bold markers, keeping the
    wording verbatim so lexical grounding against the raw source still hits."""
    s = _PAGE_RE.sub('', s)
    lines = [re.sub(r'^\s*#{1,6}\s*', '', ln).rstrip() for ln in s.splitlines()]
    return "\n".join(lines).strip()


def _clean_prose(block: str) -> str:
    """Keep the substantive paragraphs of a supporting-text block: drop code
    fences, images, page markers, table rows and short figure/table captions."""
    block = _CODEFENCE_RE.sub(' ', block)
    block = _NONTEXT_RE.sub('', block)
    block = _IMG_RE.sub('', block)
    block = _PAGE_RE.sub('', block)
    keep = []
    for para in re.split(r'\n\s*\n', block):
        p = " ".join(para.split())
        if not p or p.startswith('|') or p.startswith('#'):
            continue
        if _FIGCAP_RE.match(p):
            continue
        keep.append(p)
    return "\n\n".join(keep).strip()


_ANY_GRADE_RE = re.compile(
    r'\(\s*[12]\s*(?:\||1)?\s*[⊕' + _OPEN_SYMBOLS + r'][⊕' + _OPEN_SYMBOLS + r'\s]{1,4}\)'
    r'|\(\s*Ungraded[^)]{0,40}\)')
_UNHEADED_MIN = 250          # chars of trailing prose worth splitting off


def _split_statement_rationale(chunk: str) -> tuple[str, str]:
    """Split a graded recommendation from unheaded rationale that follows it.

    Cut after the last grade tag and any punctuation on its line. The last
    tag matters because a recommendation can have several graded bullets.
    Treat the remainder as rationale only when it has enough text and starts
    with prose. A bullet can continue the recommendation.
    """
    grades = list(_ANY_GRADE_RE.finditer(_delatex(chunk)))
    if not grades:
        return chunk.strip(), ""
    tail = re.match(r'[^\S\n]*[.):\]]*', chunk[grades[-1].end():])
    stmt_end = grades[-1].end() + (tail.end() if tail else 0)
    remainder = chunk[stmt_end:]
    if re.match(r'\s*[-•*•]', remainder):
        return chunk.strip(), ""
    rationale = _clean_prose(remainder)
    if len(rationale) < _UNHEADED_MIN:
        return chunk.strip(), ""
    return chunk[:stmt_end].strip(), rationale


def _looks_like_recommendation(text_from_match: str) -> bool:
    """Check whether a bare-numeric anchor begins a recommendation.

    Use only the first line so a short section title cannot inherit
    recommendation wording from the paragraph below it.
    """
    first_line = text_from_match.split('\n', 1)[0]
    if len(first_line) > 100:
        return True
    if _REC_LANGUAGE_RE.search(first_line):
        return True
    return bool(_parse_grade(first_line)[2])


_PARA_SPLIT_RE = re.compile(r'\n\s*\n')


def _anchor_for_keyword(text: str, m: re.Match) -> int:
    """Find the source offset for a Recommendation N heading.

    Normally the heading is the anchor. If another heading follows and the
    preceding paragraph carries a grade, anchor on that paragraph. This
    handles recommendation 4.1 in the hospitalized-adults guideline, where
    the statement appears above its label.
    """
    after = text[m.end():m.end() + 200].lstrip()
    if not (after.startswith('#') or _SUPPORT_HEAD_RE.match(after)):
        return m.start()
    paras = _PARA_SPLIT_RE.split(text[:m.start()].rstrip())
    if paras and _ANY_GRADE_RE.search(_delatex(paras[-1])):
        start = text.rfind(paras[-1], 0, m.start())
        if start != -1:
            return start
    return m.start()


def _rec_matches(text: str, disambiguate: bool = True) -> list[tuple[int, str]]:
    """(pos, rec_number) for every recommendation anchor, in document order.
    Family B's keyword form wins outright when present; otherwise the validated
    bare-numeric form is used.

    A rec_number repeated within one body is suffixed "-2", "-3", … so keys stay
    unique. This fires exactly once in the corpus: Diagnosis of Cushing's prints
    two DIFFERENT recommendations both numbered 3.8 in its body (its front list
    numbers the second one 3.9 -- an internal inconsistency in the 2008 source).
    Both statements are kept verbatim; only the metadata key is disambiguated."""
    raw: list[tuple[int, str]] = []
    keyword = list(_KEYWORD_ITEM_RE.finditer(text))
    if keyword:
        raw = [(_anchor_for_keyword(text, m), m.group('num')) for m in keyword]
    else:
        for m in _BARE_ITEM_RE.finditer(text):
            if _looks_like_recommendation(text[m.start():m.start() + 700]):
                raw.append((m.start(), m.group('num')))

    if not disambiguate:
        return raw
    seen: dict[str, int] = {}
    out: list[tuple[int, str]] = []
    for pos, num in raw:
        seen[num] = seen.get(num, 0) + 1
        out.append((pos, num if seen[num] == 1 else f"{num}-{seen[num]}"))
    return out


def _body_start(text: str) -> int | None:
    """Offset where the detailed chapter body begins = the first recommendation
    number already seen earlier in the document (i.e. the first restatement).
    None when no number repeats, in which case the whole document is the body.

    The offset is then walked BACK to the heading that opens that recommenda-
    tion's chapter, when one sits between it and the previous recommendation.
    Without this the body would start at the statement itself and the opening
    chapter heading would be stranded in front matter -- costing every
    recommendation in chapter 1 its section_title."""
    # disambiguate=False: this function DETECTS the front-list restatement by
    # spotting a repeated number, so it must see the raw numbers.
    matches = _rec_matches(text, disambiguate=False)
    seen: set[str] = set()
    first_repeat = None
    prev_rec_end = 0
    for pos, num in matches:
        if num in seen:
            first_repeat = pos
            break
        seen.add(num)
        prev_rec_end = pos
    if first_repeat is None:
        return None

    candidates = [m.start() for m in _CHAPTER_HEAD_RE.finditer(text, prev_rec_end, first_repeat)]
    candidates += [m.start() for m in _QUESTION_RE.finditer(text, prev_rec_end, first_repeat)]
    return min(candidates) if candidates else first_repeat


def _expand_range(raw: str) -> list[str]:
    """A numbered support heading's rec reference -> the numbers it covers.
    "3.4" -> ["3.4"]; the range form "3.6–3.8" -> ["3.6", "3.7", "3.8"]."""
    parts = re.split(r'\s*[–—-]\s*', raw.strip())
    if len(parts) != 2:
        return [raw.strip()]
    lo, hi = parts
    lo_bits, hi_bits = lo.split('.'), hi.split('.')
    if len(lo_bits) != len(hi_bits) or lo_bits[:-1] != hi_bits[:-1]:
        return [lo, hi]
    try:
        start, end = int(lo_bits[-1]), int(hi_bits[-1])
    except ValueError:
        return [lo, hi]
    if not 0 <= end - start <= 20:
        return [lo, hi]
    prefix = lo_bits[:-1]
    return ['.'.join(prefix + [str(i)]) for i in range(start, end + 1)]


def _section_map(text: str) -> dict[str, str]:
    """{numeric prefix -> heading text} for real numbered chapter headings.
    Support headings that happen to be numbered ("## 3.1 Evidence") are excluded
    -- they document chapter 3.1's recommendation, they are not chapter 3.1."""
    smap: dict[str, str] = {}
    for m in _CHAPTER_HEAD_RE.finditer(text):
        title = m.group('title').strip()
        if _SUPPORT_TITLE_ONLY_RE.match(title) or _GENERIC_HEAD_RE.match(title):
            continue
        smap[m.group('num')] = m.group(0).lstrip('#').strip()
    return smap


def _nearest_topic_heading(text: str, pos: int) -> str | None:
    """Best topical label before pos: the nearest "Question N. …" line (Family B
    frames each recommendation that way), else the nearest heading that is not
    guideline machinery."""
    last_q = None
    for m in _QUESTION_RE.finditer(text, 0, pos):
        last_q = m.group('t').strip()
    last_h = None
    for m in _HEADING_ANY_RE.finditer(text, 0, pos):
        title = m.group('t').strip()
        if _GENERIC_HEAD_RE.match(title) or _SUPPORT_TITLE_ONLY_RE.match(title):
            continue
        last_h = (m.start(), title)
    if last_q and (last_h is None or last_h[0] < text.rfind(last_q, 0, pos)):
        return last_q
    return last_h[1] if last_h else last_q


def _section_for(num: str | None, smap: dict[str, str], text: str, pos: int) -> str | None:
    """section_title for a recommendation: longest numeric-prefix match of its
    number against the chapter map (robust when the statement sits far from its
    heading), else the nearest topical heading."""
    if num:
        parts = num.rstrip('abcdefghijklmnopqrstuvwxyz').split('.')
        for cut in range(len(parts), 0, -1):
            key = '.'.join(parts[:cut])
            if key in smap:
                return smap[key]
    return _nearest_topic_heading(text, pos)


# ── node construction ───────────────────────────────────────────────────────
def _make_parent(chunk: str, filename: str, section_title: str | None, rec_number: str | None,
                 node_kind: str, cor: str | None, grade: str | None, grade_raw: str | None) -> dict:
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': chunk,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': section_title,
            'rec_number': rec_number,
            'node_kind': node_kind,
            'class_of_recommendation': cor,
            'evidence_grade': grade,
            'grade_raw': grade_raw,
            'grading_system': 'Endocrine_GRADE_symbol' if grade_raw else None,
            'char_count': len(chunk),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        }
    }


def _make_child(parent: dict, text: str) -> dict:
    """A practice_point child carrying one supporting-text block, linked by
    parent_id (mirrors kdigo._make_child / aha_acc_table._make_support_node)."""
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
            'token_count': None,
            'parent_id': parent['node_id'],
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    """Parse the detailed body into recommendations plus their supporting text.

    Emission order is document order: each recommendation is followed by the
    support blocks bound to it, with shared (run >= 2) blocks emitted once as
    section-level context nodes at the position where they occur."""
    body_at = _body_start(text)
    nodes: list[dict] = []

    if body_at is None:
        body_at = 0
    # NO front_matter node is emitted. Everything before body_at is the title
    # page, abstract and the "List of Recommendations" block -- and that block is
    # a verbatim restatement of every recommendation WITHOUT its evidence. Kept
    # as a node it would duplicate all of them in the graph, which is the exact
    # thing body-anchored parsing exists to avoid.
    body = text[body_at:]

    # Cut the trailing methods / references / disclosures apparatus off the body
    # and DISCARD it -- no appendix node is emitted, for the same reason no
    # front_matter node is. pipelines/graph/build_graph.py maps every node_type
    # =="parent" into the :Recommendation tier, so an emitted appendix would enter
    # the knowledge graph as a recommendation despite carrying no clinical
    # guidance at all.
    m = _APPENDIX_RE.search(body)
    if m:
        body = body[:m.start()]

    smap = _section_map(body)
    # Rec numbers explicitly named by SOME numbered support heading; used below
    # to stop a parent-numbered block from swallowing a sub-item that has its own.
    claimed: set[str] = set()
    for _m in _SUPPORT_HEAD_RE.finditer(body):
        if _m.group('num'):
            claimed.update(_expand_range(_m.group('num')))

    # ── event list: recommendations, support headings, chapter terminators ──
    events: list[tuple[int, str, object]] = []
    for pos, num in _rec_matches(body):
        events.append((pos, 'rec', num))
    for m in _SUPPORT_HEAD_RE.finditer(body):
        events.append((m.start(), 'support', m))
    for m in _CHAPTER_HEAD_RE.finditer(body):
        title = m.group('title').strip()
        if _SUPPORT_TITLE_ONLY_RE.match(title) or _GENERIC_HEAD_RE.match(title):
            continue
        events.append((m.start(), 'chapter', None))
    events.sort(key=lambda e: (e[0], {'chapter': 0, 'rec': 1, 'support': 2}[e[1]]))

    # ── walk ────────────────────────────────────────────────────────────────
    # `slots` preserves document order: a rec slot carries its own children
    # a context slot is a standalone shared/orphan practice_point.
    slots: list[dict] = []
    # Keyed by the number AS PRINTED (the "-2" disambiguating suffix stripped) and
    # overwritten as the walk proceeds, so a numbered support heading resolves to
    # the MOST RECENT recommendation carrying that number rather than to an
    # identically-numbered one from far earlier in the document.
    by_number: dict[str, dict] = {}
    run: list[dict] = []          # recs seen since the last support block
    last_binding: list[dict] = []  # what the previous support block bound to

    for i, (pos, kind, payload) in enumerate(events):
        end = events[i + 1][0] if i + 1 < len(events) else len(body)
        chunk = body[pos:end]

        if kind == 'chapter':
            # Terminator only: caps the preceding block so supporting text can
            # never leak across a chapter boundary into the next chapter's recs.
            run = []
            last_binding = []
            continue

        if kind == 'rec':
            num = str(payload)
            statement, rationale = _split_statement_rationale(_strip_markers(chunk))
            # When the anchor was moved above an inverted heading, that heading
            # now trails the statement; drop it rather than keep it mid-node.
            statement = re.sub(r'\s*\n\s*Recommendations?\s+\d+(?:\.\d+)?[a-z]?[.:]?\s*$',
                               '', statement).strip()
            if not statement:
                continue
            cor, grade, grade_raw = _parse_grade(statement)
            section = _section_for(num, smap, body, pos)
            node = _make_parent(statement, filename, section, num,
                                "recommendation", cor, grade, grade_raw)
            slot = {'rec': node, 'children': []}
            if rationale:
                slot['children'].append(_make_child(node, rationale))
            slots.append(slot)
            by_number[re.sub(r'-\d+$', '', num)] = slot
            run.append(slot)
            continue

        # support block
        m: re.Match = payload  # type: ignore[assignment]
        heading = m.group('title').strip().rstrip(':')
        prose = _clean_prose(chunk[m.end() - m.start():])
        if not prose:
            continue

        binding: list[dict] = []
        if m.group('num'):
            for n in _expand_range(m.group('num')):
                if n in by_number and by_number[n] not in binding:
                    binding.append(by_number[n])
                # A block numbered for a parent also documents that parent's
                # SUB-ITEMS, unless a more specific heading claims them itself:
                # "## 3.8 Remarks" covers 3.8.3/3.8.4/3.8.5, which have no
                # heading of their own, but not 3.8.1/3.8.2, which do.
                for key, slot in by_number.items():
                    if key.startswith(f"{n}.") and key not in claimed and slot not in binding:
                        binding.append(slot)
            # Drop only what this block actually claimed; sibling recommendations
            # stay in the run so a later block can still pick them up.
            run = [s for s in run if s not in binding]
        if not binding:
            if run:
                binding, run = run, []
            elif last_binding:
                binding = last_binding
        last_binding = binding

        node_text = f"{heading}\n\n{prose}"

        if len(binding) == 1:
            binding[0]['children'].append(_make_child(binding[0]['rec'], node_text))
        else:
            # Shared across a run of recommendations (or orphaned before the
            # first one): one section-level context node, ESC-style.
            if binding:
                ref = binding[0]['rec']['metadata']
                section, rec_number = ref['section_title'], ref['rec_number']
            else:
                section, rec_number = _nearest_topic_heading(body, pos), None
            slots.append({'context': _make_parent(node_text, filename, section, rec_number,
                                                  "practice_point", None, None, None)})

    for slot in slots:
        if 'context' in slot:
            nodes.append(slot['context'])
        else:
            nodes.append(slot['rec'])
            nodes.extend(slot['children'])

    return nodes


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
        # Re-anchor sub-chunks on the RECOMMENDATION rather than on their
        # immediate parent. chunk_parent() links a chunk to the node it split,
        # which for an oversized SUPPORT CHILD is itself a child --
        # pipelines/graph/build_graph.py maps node_type=="parent" to
        # :Recommendation and everything else to :Chunk, so that would emit a
        # Chunk-[:HAS_CHUNK]->Chunk edge at depth 2. hier_rec_retrieval.py maps
        # chunk hits back to their recommendation with a SINGLE hop
        # ("MATCH (r:Recommendation)-[:HAS_CHUNK]->(c)"), so a depth-2 chunk
        # could be returned by vector search and never resolve to its
        # recommendation. A flat chunk tier matches every other org.
        anchor = node['metadata'].get('parent_id') or node['node_id']
        for sub in chunk_parent(node, encoder):
            sub['metadata']['parent_id'] = anchor
            all_nodes.append(sub)
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("Endocrine Society chunking pipeline")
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
