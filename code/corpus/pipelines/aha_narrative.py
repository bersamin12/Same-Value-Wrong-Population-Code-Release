"""Parse older AHA/ACC guidelines that print graded recommendations in prose.

Use Class/LOE headings and inline grade markers to associate recommendations
and their supporting prose.

Usage:
    python -m pipelines.aha_narrative [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re

from pipelines.common import aha_premodular_common as C

ORGANIZATION = "AHA/ACC"
TEMPLATE = "aha_narrative"

# Any markdown heading: (hashes, heading-text).
_HEADING_LINE_RE = re.compile(r'(?m)^(#{1,6})\s+(.+?)\s*$')
# A COR token at the END of a heading -- either a standalone "Class I" heading or
# the tail of a "... Recommendations CLASS I" chapter heading. Case-insensitive.
_CLASS_TAIL_RE = re.compile(
    r'(?:Class|CLASS)\s+(III|IIa|IIb|I)(?:\s*:\s*(Harm|No\s+Benefit))?\s*$',
    re.IGNORECASE,
)
_STANDALONE_CLASS_RE = re.compile(r'^(?:Class|CLASS)\s+(?:III|IIa|IIb|I)\b', re.IGNORECASE)
# Numbered narrative item start: "1. ", "2. " ...
_ITEM_START_RE = re.compile(r'(?m)^(\d+)\.\s+')
_LOE_TAG_RE = re.compile(r'\(Level of Evidence:\s*([A-C](?:-[A-Z]{1,2})?)\)', re.IGNORECASE)

# CV-Risk grade line, e.g. "ACC/AHA COR: I; LOE: B" (heading, colon+semicolon) or
# "ACC/AHA COR III: No Benefit, LOE: B" (bare, no colon after COR, comma). Daggers
# tolerated after the COR and LOE tokens.
_DAGGER = r'[†‡§¶‖*]?'
_GRADE_LINE_RE = re.compile(
    r'ACC/AHA\s+COR:?\s*(III|IIa|IIb|I)(?:\s*:\s*(Harm|No\s+Benefit))?' + _DAGGER +
    r'\s*[,;]\s*LOE:?\s*([A-C](?:-[A-Z]{1,2})?)' + _DAGGER,
    re.IGNORECASE,
)
_REC_PARA_RE = re.compile(r'(?im)^Recommendation\s+(\d+)\.\s+')
# A Critical Question statement: a line "CQ1. "..."" (the panel's evidence questions).
_CQ_RE = re.compile(r'(?m)^CQ(\d+)\.\s+(.+)')
# Any grade-line fragment (heading or bare) -- never a section title / prose paragraph.
_GRADE_ANY_RE = re.compile(r'(?:NHLBI\s+Grade:|ACC/AHA\s+COR)', re.IGNORECASE)
_LEAD_NUM_RE = re.compile(r'^(\d+)\.')


def _cor_label(roman: str, suffix: str | None) -> str:
    roman = roman.upper()
    roman = {"IIA": "IIa", "IIB": "IIb"}.get(roman, roman)
    if suffix:
        return f"{roman}: {' '.join(suffix.split()).title()}"
    return roman


# ─────────────────────────── Class-heading branch ──────────────────────────

def _chapter_title(hclean: str) -> str:
    """Section label for a rec-chapter: the heading with any trailing 'CLASS X' removed."""
    t = _CLASS_TAIL_RE.sub('', hclean).strip().rstrip(':').strip()
    return t or hclean


def _class_branch(text: str, filename: str) -> list[tuple[int, dict]]:
    """Read numbered recommendations beneath Class headings and their surrounding prose.

    A recommendation chapter names recommendations or contains a graded item
    in its immediate region. Standalone Class headings stay part of their
    parent chapter. Attach residual prose to the nearest recommendation
    chapter and return (source_offset, node) pairs for document-order merging.
    """
    if not _LOE_TAG_RE.search(text):
        return []          # not a Class-heading doc (e.g. CV Risk) -> grade branch owns it
    headings = list(_HEADING_LINE_RE.finditer(text))
    n = len(headings)
    infos = []
    for idx, hm in enumerate(headings):
        htext = hm.group(2).strip()
        hclean = C.strip_footnotes(htext)
        rstart = hm.end()
        rend = headings[idx + 1].start() if idx + 1 < n else len(text)
        region = text[rstart:rend]
        standalone = bool(_STANDALONE_CLASS_RE.match(hclean))
        is_rec_region = bool(re.search(r'(?ms)^\d+\.\s.*?\(Level of Evidence:', region))
        rec_chapter = (not standalone) and (
            'recommendation' in hclean.lower() or is_rec_region)
        infos.append(dict(level=len(hm.group(1)), htext=htext, hclean=hclean,
                          rstart=rstart, region=region, standalone=standalone,
                          rec_chapter=rec_chapter))

    out: list[tuple[int, dict]] = []
    section: str | None = None
    cor: str | None = None
    implicit = False
    stack: list[int] = []          # ancestor heading indices, outermost -> nearest
    chap_no: dict[int, int] = {}   # owning idx -> sequential chapter number (pp rec_number)
    pp_count: dict[int, int] = {}

    for idx, info in enumerate(infos):
        while stack and infos[stack[-1]]['level'] >= info['level']:
            stack.pop()
        ancestors = list(stack)
        stack.append(idx)

        htext, hclean, region, rstart = info['htext'], info['hclean'], info['region'], info['rstart']

        # ---- recommendations (identical logic) ----
        tail = _CLASS_TAIL_RE.search(hclean)
        standalone = info['standalone']
        if tail:
            cor = _cor_label(tail.group(1), tail.group(2))
            implicit = False
            if not standalone:
                section = _CLASS_TAIL_RE.sub('', hclean).strip().rstrip(':').strip() or section
        else:
            section = htext
            if re.search(r'Recommendation', htext, re.IGNORECASE):
                cor, implicit = "I", True
            else:
                cor, implicit = None, False

        items = list(_ITEM_START_RE.finditer(region))
        for j, im in enumerate(items):
            search_end = items[j + 1].start() if j + 1 < len(items) else len(region)
            loe_m = _LOE_TAG_RE.search(region, im.end(), search_end)
            if not loe_m:
                continue  # not a graded recommendation statement
            item_text = region[im.start():loe_m.end()].strip()
            ordinal = im.group(1)
            base = cor.split(':')[0].strip() if cor else 'NA'
            tagged = " (implied)" if implicit else ""
            grade_raw = (f"Class {cor}{tagged} / {loe_m.group(0)}" if cor else loe_m.group(0))
            out.append((rstart + im.start(), C.make_rec_node(
                filename, TEMPLATE, section=section or "Recommendations",
                rec_number=f"{base}-{ordinal}",
                text=item_text, cor=cor, loe=loe_m.group(1), grade_raw=grade_raw,
            )))

        # ---- section-level practice_point (rec-bearing sections only) ----
        owning = next((c for c in [idx] + ancestors[::-1] if infos[c]['rec_chapter']), None)
        if owning is None:
            continue
        prose = C.clean_prose(region)
        if not prose:
            continue
        # Sub-label = this region's heading, UNLESS it is the owning chapter itself or a
        # standalone Class tier heading. Section rationale often trails after the last
        # Class rec-block (so it lands in a "##### Class IIa/III" region); labelling that
        # prose "Class IIa" makes it read as a demoted recommendation -- it is not (the
        # graded rec is a separate recommendation node). Such prose is section-level.
        sub = None if (idx == owning or info['standalone']) else hclean
        node_text = f"{sub}\n\n{prose}" if sub else prose
        if owning not in chap_no:
            chap_no[owning] = len(chap_no) + 1
        pp_count[owning] = pp_count.get(owning, 0) + 1
        out.append((rstart, C.make_pp_node(
            filename, TEMPLATE, section=_chapter_title(infos[owning]['hclean']),
            rec_number=f"{chap_no[owning]}.pp{pp_count[owning]}", text=node_text,
        )))
    return out


# ─────────────────────────── grade-line branch ─────────────────────────────

def _grade_branch(text: str, filename: str) -> list[tuple[int, dict]]:
    """CV-Risk (recs-at-end narrative). Emits, in document order:
      * recommendations ('Recommendation N.' paragraph + its adjacent grade line)
      * the two Critical Question statements ("CQ1. ...", "CQ2. ...") as practice_points
      * section-level supportive prose as practice_points -- one per body heading region
        (from chapter 3 onward), with the recommendation text + grade lines masked out so
        rec text never bleeds into a practice_point, and headings/tables/figures dropped.
    Returns (source_offset, node) pairs for the document-order merge."""
    out: list[tuple[int, dict]] = []
    rec_starts = list(_REC_PARA_RE.finditer(text))
    if not rec_starts:
        return out
    headings = list(_HEADING_LINE_RE.finditer(text))

    def section_hd(pos: int) -> str | None:
        sec = None
        for hm in headings:
            if hm.start() >= pos:
                break
            h = hm.group(2).strip()
            if 'NHLBI Grade' in h or _GRADE_LINE_RE.search(h):
                continue  # a grade-line heading is not a section
            sec = h
        return sec

    # ---- recommendations (unchanged extraction) + record each rec's consumed span ----
    masked = list(text)   # rec text + grade line blanked so they never enter a pp

    def blank(a: int, b: int) -> None:
        for i in range(a, min(b, len(masked))):
            if masked[i] != '\n':
                masked[i] = ' '

    for i, rm in enumerate(rec_starts):
        start = rm.start()
        region_end = rec_starts[i + 1].start() if i + 1 < len(rec_starts) else len(text)
        for hm in headings:
            if hm.start() <= start or hm.start() >= region_end:
                continue
            h = hm.group(2).strip()
            if 'NHLBI Grade' in h or _GRADE_LINE_RE.search(h):
                continue
            region_end = hm.start()
            break
        region = text[start:region_end]

        gm = _GRADE_LINE_RE.search(region)
        if gm:
            cor = _cor_label(gm.group(1), gm.group(2))
            loe = gm.group(3).upper()
            grade_raw = gm.group(0).strip()
            gl_line_start = region.rfind('\n', 0, gm.start()) + 1
            rec_text = region[:gl_line_start].strip()
            nl = region.find('\n', gm.end())
            consumed = region_end if nl < 0 else start + nl
        else:
            cor = loe = None
            grade_raw = 'ungraded'
            para_end = region.find('\n\n')
            rec_text = (region if para_end < 0 else region[:para_end]).strip()
            consumed = region_end if para_end < 0 else start + para_end
        if not rec_text:
            continue
        blank(start, consumed)
        out.append((start, C.make_rec_node(
            filename, TEMPLATE, section=section_hd(start) or "Recommendations",
            rec_number=f"CV-{rm.group(1)}", text=rec_text, cor=cor, loe=loe, grade_raw=grade_raw,
        )))

    # ---- Critical Question statements -> practice_points (deduped by number) ----
    seen_cq: set[str] = set()
    for cm in _CQ_RE.finditer(text):
        n = cm.group(1)
        if n in seen_cq:
            continue
        seen_cq.add(n)
        out.append((cm.start(), C.make_pp_node(
            filename, TEMPLATE, section=f"Critical Question {n}",
            rec_number=f"CQ-{n}", text=cm.group(0).strip())))

    # ---- section-level supportive prose: one pp per body heading region (chapter 3+),
    #      over the masked text so recs/grade lines are excluded ----
    masked_text = "".join(masked)
    body_start = next((hm.start() for hm in headings
                       if (m := _LEAD_NUM_RE.match(hm.group(2).strip())) and int(m.group(1)) >= 3),
                      C.chapter_start(text, rec_starts[0].start()))
    body_hs = [hm for hm in headings if hm.start() >= body_start]
    ppc = 0
    for i, hm in enumerate(body_hs):
        title = C.strip_footnotes(hm.group(2).strip())
        if 'NHLBI Grade' in title or _GRADE_ANY_RE.search(title):
            continue
        rstart = hm.end()
        rend = body_hs[i + 1].start() if i + 1 < len(body_hs) else len(text)
        prose = C.clean_prose(masked_text[rstart:rend])
        if not prose:
            continue
        ppc += 1
        out.append((rstart, C.make_pp_node(
            filename, TEMPLATE, section=title or "Risk Assessment",
            rec_number=f"pp{ppc}", text=prose)))
    return out


# ─────────────────────────── entrypoints ───────────────────────────────────

def build_parent_nodes(text: str, filename: str) -> list[dict]:
    combined = _class_branch(text, filename) + _grade_branch(text, filename)
    combined.sort(key=lambda pn: pn[0])   # document order (context adjacent to its recs)
    return [node for _, node in combined]


def process_file(path, encoder):
    return C.process_file(path, encoder, TEMPLATE, build_parent_nodes)


def main():
    C.run_main("AHA/ACC pre-modular NARRATIVE graded-prose pipeline", TEMPLATE, build_parent_nodes)


if __name__ == "__main__":
    main()
