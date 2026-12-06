"""ASE (American Society of Echocardiography) chapter-box chunking pipeline.

Extracts chapter-end Recommendations and Key Points boxes into atomic parent nodes
while retaining narrative sections as context and dropping figure/reference boilerplate.

Usage:
    python -m pipelines.ase [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ASE"
TEMPLATE = "ase"
GRADING_SYSTEM = "ASE_ungraded"

_STRESS_ECHO_DOC = "ASE 2020 Stress Echo IHD.md"
_VALVE_STENOSIS_DOC = "ASE 2009 Valve Stenosis.md"

_HEADING_RE = re.compile(r'(?m)^(#{1,6})\s+(.+?)\s*$')

# The two box labels, matched on heading TEXT at any depth: the same semantic
# level alternates between ##/###/#### inside a single document (2022 RHD writes
# both "### Key Points:" and "#### Key Points"), so depth carries no information.
_KP_BOX_RE = re.compile(r'^Key\s+Points?\b', re.IGNORECASE)
_REC_BOX_RE = re.compile(
    r'^(?:Recommendations?|Recommendations?\s+and\s+Key\s+Points?'
    r'|Key\s+Points?\s+and\s+Recommendations?|Summary\s+of\s+Recommendations?)\b', re.IGNORECASE)

# ASE papers are TITLED "Recommendations for <topic>: A Report from the American
# Society of Echocardiography", which matches _REC_BOX_RE exactly as a real box
# heading does. Unguarded, the entire front matter (author list, disclosures,
# reprint address, abbreviation glossary) parses as one giant recommendation box.
_DOC_TITLE_RE = re.compile(
    r':\s*(?:A|An)\s+(?:Report|Update|Expert\s+Consensus|Consensus)\b'
    r'|\bfrom\s+the\s+American\s+Society\s+of\s+Echocardiography\b'
    r'|\bEndorsed\s+by\b', re.IGNORECASE)

# A real document section heading: it opens with a section number ("IV.", "A.",
# "B.1.", "3."). This is what groups boxes into chapters, and it is matched on
# text rather than depth for the reason given above -- 2022 RHD follows
# "### Recommendations" with "#### C. Rheumatic Aortic Valve", one level DEEPER.
_SECTION_NUM_RE = re.compile(r'^(?:[IVXLCDM]+|[A-Z]|\d+)(?:\.\d+)*\s*[.)]\s+\S')

# Box items. "1-" is 2022 HOCM Multimodality Imaging's own numbering, not OCR damage.
_ITEM_RE = re.compile(r'^\s*(?:(\d+)\s*[.\-)]|[•‣▪·*○◦]|-)\s+(?=\S)')

# Lines that are never box content: images, OCR page markers, Bedrock caption
# artifacts, table rows, figure/table captions.
_NOISE_LINE_RE = re.compile(
    r'^\s*(?:\||!\[|<!--\s*page|\*?BEDROCK_CAPTION|NON-TEXT:|'
    r'Figure\s+\d|Table\s+\d|Supplemental\s|Video\s+\d)', re.IGNORECASE)

_PAGE_COMMENT_RE = re.compile(r'^<!--\s*page\s+\d+\s*-->$', re.IGNORECASE)

# Skip front matter and closing editorial material when reading box items.
# For example, the closing reviewer acknowledgment in the 2016 diastolic
# dysfunction guideline was being picked up as a recommendation.
_APPARATUS_RE = re.compile(
    r'^(?:TABLE\s+OF\s+CONTENTS'
    r'|Reprint\s+requests?\b|Attention\s+ASE\s+Members?\b|Keywords?\s*:'
    r'|Copyright\b|https?://|doi\b|\d{4}-\d{4}/'
    r'|From\s+(?:the\s+)?[A-Z][\w.\- ]+(?:University|Hospital|Center|Centre|Clinic|College|Institute)'
    r'|This\s+document\s+was\s+reviewed\s+by'
    r'|ASE\s+reviewers?\s+included\b'
    r'|(?:Conflicts?\s+of\s+Interest|Disclosures?|Acknowledge?ments?|References?|'
    r'Notice\s+and\s+Disclaimer|Supplementary\s+Data)\b\s*[:.]?\s*$'
    r'|[A-Z][a-z]+\s+[A-Z]\.?\s+[A-Z][a-z]+,\s+(?:MD|PhD|RDCS|RCS|RN|BS|MS|FASE)\b)',
    re.IGNORECASE)

# Where the document's substantive content begins. Everything before the first
# numbered section heading (or an INTRODUCTION heading) is front matter, and no
# chapter-prose window may open inside it.
_CONTENT_START_RE = re.compile(r'^(?:INTRODUCTION|OVERVIEW|PREAMBLE)\b', re.IGNORECASE)

# A box label that names its own topic ("Recommendations for Performance of
# Echocardiography in Patients with Suspected LV Thrombus"). These are ordinary
# SECTION headings whose body is narrative interleaved with the directives, not
# bounded callouts -- 2015 Cardiac Source of Embolism is written entirely this
# way -- so only explicitly marked items count as box content there. A BARE label
# ("Recommendations", "Key Points:") is a true ruled box, where an unmarked
# paragraph is a bullet whose marker the PDF->Markdown conversion dropped: the
# Recommendations box on p.6 of 2022 RHD holds three bullets, and the conversion
# preserved the marker on only the second.


def _is_doc_title(title: str) -> bool:
    return bool(_DOC_TITLE_RE.search(title))


def _box_kind(title: str) -> str | None:
    """'rec' | 'kp' | None for a heading's text. Checked in this order because
    "Recommendations and Key Points" (2022 HOCM MMI) and "Key Points and
    Recommendations for Prosthetic Aortic Valves" (2024 Prosthetic Valve) are
    single merged boxes of directives, not Key Points boxes."""
    t = title.strip()
    if _is_doc_title(t):
        return None
    if _REC_BOX_RE.match(t):
        return 'rec'
    if _KP_BOX_RE.match(t):
        return 'kp'
    return None


def _box_items(text: str, headings: list[re.Match], idx: int) -> tuple[list[dict], int]:
    """Return the consecutive item paragraphs and ending offset for a callout box.

    The source box can have a title promoted to a heading before the first item,
    or subheadings between items that qualify their strength. Keep those local
    headings as labels. Stop at another box, a numbered section, a heading no
    deeper than the box level, or a non-item paragraph.
    """
    box_level = len(headings[idx].group(1))
    items: list[dict] = []
    sublabel: str | None = None
    started = False
    pos = headings[idx].end()
    end = len(text)

    for nxt in headings[idx + 1:]:
        title = nxt.group(2).strip()
        if _box_kind(title) or _SECTION_NUM_RE.match(title) or len(nxt.group(1)) <= box_level:
            end = nxt.start()
            break
    region = text[pos:end]

    # walk paragraphs, letting absorbed sub-headings set the sub-label
    # Pass 1: paragraphs of the region, each tagged marked/unmarked, carrying the
    # sub-label in force. Two passes are needed because whether an UNMARKED
    # paragraph is an item depends on how long this box's MARKED items are (below).
    paras: list[dict] = []
    for para in re.split(r'\n\s*\n', region):
        lines = [ln for ln in para.splitlines() if ln.strip() and not _NOISE_LINE_RE.match(ln)]
        if not lines:
            continue
        block = "\n".join(lines)
        head = _HEADING_RE.match(block)
        if head:
            sublabel = head.group(2).strip()
            rest = block[head.end():].strip()
            if not rest:
                continue
            block = rest
        m = _ITEM_RE.match(block.splitlines()[0])
        if m:
            paras.append({'marked': True, 'text': block[m.end():].strip(),
                          'number': m.group(1), 'sublabel': sublabel})
        else:
            paras.append({'marked': False, 'text': block.strip(),
                          'number': None, 'sublabel': sublabel})

    # The converter sometimes drops bullet markers. Keep an unmarked paragraph
    # if it borders a marked item and fits the length cap for that box. This
    # excludes long narrative paragraphs and other material below the box.
    # Boxes with no marked items fall to the LLM pass.
    marked_lens = sorted(len(p['text']) for p in paras if p['marked'])
    if not marked_lens:
        keep = [p['marked'] for p in paras]
    else:
        median = marked_lens[len(marked_lens) // 2]
        cap = max(400, 2 * median)
        keep = [p['marked'] or (len(p['text']) <= cap and (
                    (i and paras[i - 1]['marked']) or
                    (i + 1 < len(paras) and paras[i + 1]['marked'])))
                for i, p in enumerate(paras)]

    for p, k in zip(paras, keep):
        if not k:
            if started:
                break               # past the box border
            continue                # box preamble
        started = True
        # A sub-label repeated as body text ("Echocardiography Recommended.") is
        # the heading echoed by the conversion, not an item.
        echoes_sublabel = (p['sublabel'] is not None
                           and p['text'].rstrip('.').strip().lower() == p['sublabel'].rstrip(':.').strip().lower())
        if len(p['text']) >= 25 and not echoes_sublabel and not _APPARATUS_RE.match(p['text']):
            items.append({'text': p['text'], 'number': p['number'], 'sublabel': p['sublabel']})
    return items, end


def _section_for(headings: list[re.Match], idx: int) -> str:
    """The chapter a box belongs to: the nearest preceding numbered document
    section heading. Falls back to the nearest heading that is neither a box
    label (which would title every node "Key Points") nor a bare abbreviation
    label such as "##### ASD"."""
    for prev in reversed(headings[:idx]):
        title = prev.group(2).strip()
        if _SECTION_NUM_RE.match(title):
            return title
    for prev in reversed(headings[:idx]):
        title = prev.group(2).strip()
        if _box_kind(title) or _is_doc_title(title):
            continue
        if len(title.split()) >= 2:
            return title
    return "Front Matter"


def _clean_prose(block: str) -> str:
    """Substantive prose paragraphs of a chapter: drops table rows, headings,
    page markers, captions and short fragments. Mirrors esc._clean_prose."""
    keep = []
    for para in re.split(r'\n\s*\n', block):
        p = " ".join(para.split())
        if not p or p.startswith('|') or p.startswith('#'):
            continue
        if _PAGE_COMMENT_RE.match(p) or _NOISE_LINE_RE.match(p):
            continue
        if _ITEM_RE.match(p) or _APPARATUS_RE.match(p):
            continue
        if len(p) >= 120:
            keep.append(p)
    return "\n\n".join(keep).strip()


def _content_start(headings: list[re.Match]) -> int:
    """Offset where front matter ends: the first numbered section or INTRODUCTION
    heading. Chapter-prose windows are floored here so the author list, affiliation
    block and table of contents never become the first chapter's practice points."""
    for h in headings:
        title = h.group(2).strip()
        if _SECTION_NUM_RE.match(title) or _CONTENT_START_RE.match(title):
            return h.start()
    return 0


def _chapter_prose(text: str, headings: list[re.Match], section_idx: int | None,
                   box_start: int, floor: int) -> list[tuple[str | None, str]]:
    """Read the prose associated with a Key Points box, split by subheading.

    Start at the later of the chapter heading and the previous box's end.
    The previous-box boundary keeps older prose from being assigned again
    when a document has no numbered chapter headings.
    """
    start = headings[section_idx].end() if section_idx is not None else 0
    start = max(start, floor)
    if start >= box_start:
        return []
    region = text[start:box_start]
    heads = [h for h in _HEADING_RE.finditer(region)]
    segs: list[tuple[str | None, int, int]] = []
    if not heads or heads[0].start() > 0:
        segs.append((None, 0, heads[0].start() if heads else len(region)))
    for i, h in enumerate(heads):
        body_end = heads[i + 1].start() if i + 1 < len(heads) else len(region)
        segs.append((h.group(2).strip(), h.end(), body_end))

    out = []
    for heading, bs, be in segs:
        prose = _clean_prose(region[bs:be])
        if prose:
            out.append((heading, prose))
    return out


def _grade_for(filename: str, statement: str, section_title: str):
    """(class_of_recommendation, evidence_grade, grade_raw, grading_system)."""
    if filename == _STRESS_ECHO_DOC:
        cor, loe, raw = grading.parse_ase_stress_echo_grade(statement)
        if raw:
            return cor, loe, raw, "ASE_COR_LOE"
    elif filename == _VALVE_STENOSIS_DOC:
        level, _, raw = grading.parse_ase_level123(f"{section_title}\n{statement}")
        if raw:
            return level, None, raw, "ASE_Level123"
    return None, None, None, GRADING_SYSTEM


def _node(text_: str, filename: str, section_title: str, rec_number: str,
          node_kind: str, grade: tuple) -> dict:
    cor, loe, grade_raw, grading_system = grade
    return {
        'node_id': str(uuid.uuid4()),
        'node_type': 'parent',
        'text': text_,
        'metadata': {
            'source_document': filename,
            'organization': ORGANIZATION,
            'template': TEMPLATE,
            'section_title': section_title,
            'rec_number': rec_number,
            'node_kind': node_kind,
            'class_of_recommendation': cor,
            'evidence_grade': loe,
            'grade_raw': grade_raw,
            'grading_system': grading_system,
            'char_count': len(text_),
            'token_count': None,
            'parent_id': None,
            'chunk_index': None,
            'oversized': None,
            'dedup_status': 'n/a',
        },
    }


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    headings = list(_HEADING_RE.finditer(text))

    # ---- locate every box and the chapter it belongs to -------------------------------
    boxes = []
    for idx, h in enumerate(headings):
        kind = _box_kind(h.group(2).strip())
        if not kind:
            continue
        items, end = _box_items(text, headings, idx)
        if not items:
            continue
        section_idx = next((i for i in range(idx - 1, -1, -1)
                            if _SECTION_NUM_RE.match(headings[i].group(2).strip())), None)
        boxes.append({'kind': kind, 'idx': idx, 'items': items,
                      'section': _section_for(headings, idx),
                      'section_idx': section_idx, 'start': h.start(), 'end': end})

    # each box's chapter-prose window is floored at the end of the previous box,
    # so no prose is attributed to two chapters (see _chapter_prose)
    prev_end = _content_start(headings)
    for b in boxes:
        b['floor'] = prev_end
        prev_end = b['end']

    # ---- group by chapter, in document order ------------------------------------------
    order: list[str] = []
    by_section: dict[str, list[dict]] = {}
    for b in boxes:
        if b['section'] not in by_section:
            by_section[b['section']] = []
            order.append(b['section'])
        by_section[b['section']].append(b)

    parents: list[dict] = []
    for sec_no, section in enumerate(order, start=1):
        group = by_section[section]
        has_rec_box = any(b['kind'] == 'rec' for b in group)

        # PROMOTION RULE: a Key Points box is supporting material only when its
        # chapter also has a Recommendations box. On its own it IS the chapter's
        # recommendation summary -- true for 10 of the 20 corpus files.
        rec_items: list[dict] = []
        pp_items: list[tuple[str | None, str]] = []
        for b in group:
            if b['kind'] == 'rec' or not has_rec_box:
                rec_items.extend(b['items'])
            else:
                pp_items.extend((it['sublabel'], it['text']) for it in b['items'])

        # No Key Points box to serve as context -> the chapter prose the box
        # summarises becomes the practice point(s), split at its sub-headings.
        if not pp_items:
            first = min(group, key=lambda b: b['start'])
            pp_items = _chapter_prose(text, headings, first['section_idx'],
                                      first['start'], first['floor'])

        for i, (heading, prose) in enumerate(pp_items, start=1):
            node_text = f"{heading}\n\n{prose}" if heading else prose
            parents.append(_node(node_text, filename, section, f"{sec_no}.{i}",
                                 'practice_point', (None, None, None, None)))

        for j, it in enumerate(rec_items, start=1):
            letter = chr(ord('a') + j - 1) if j <= 26 else f".{j}"
            section_title = f"{section} — {it['sublabel']}" if it['sublabel'] else section
            parents.append(_node(it['text'], filename, section_title, f"{sec_no}{letter}",
                                 'recommendation',
                                 _grade_for(filename, it['text'], section_title)))

    return parents


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)
    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for parent in parent_nodes:
        all_nodes.append(parent)
        # Only token-chunk a genuinely oversized RECOMMENDATION; a short one keeps its
        # full verbatim text and gets NO lone duplicate child (the old defect). The
        # chapter-context practice_point is kept WHOLE, as in esc.py.
        tc = parent['metadata'].get('token_count')
        if parent['metadata'].get('node_kind') == 'recommendation' and tc and tc > CHUNK_MAX:
            all_nodes.extend(chunk_parent(parent, encoder))
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("ASE chapter-box chunking pipeline")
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
