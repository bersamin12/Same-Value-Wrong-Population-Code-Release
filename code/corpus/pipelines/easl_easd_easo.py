"""EASL-EASD-EASO chunking pipeline.

Extracts numbered recommendation blocks with LoE/strength/consensus tags, links
accompanying rationale paragraphs, and filters out front/back matter.

Usage:
    python -m pipelines.easl_easd_easo [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "EASL_EASD_EASO"
TEMPLATE = "easl_easd_easo"


# ── structural anchors ──────────────────────────────────────────────────────
# The box heading. Depth and plurality both vary for the same construct, and a
# trailing colon shows up in some converter runs.
_BOX_RE = re.compile(r'^\s*#{1,6}\s+(?P<kind>Recommendations?|Statements?)\s*:?\s*$',
                     re.IGNORECASE)
_HEAD_RE = re.compile(r'^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*$')
# Both glyphs, used interchangeably within a single box.
_BULLET_RE = re.compile(r'^\s*[-•∙‣]\s+(?P<text>.+?)\s*$')
# A question is a plain paragraph ending in "?" -- never a heading, bullet or
# table row. Leading "(?!...)" is what keeps rhetorical questions inside a
# bulleted recommendation from opening a new block.
_QUESTION_RE = re.compile(r'^(?!\s*[#\-•∙‣|*])\s*[A-Z][^\n]*\?\s*$')
# Everything from here on is back matter: research agenda, the Appendix Delphi
# table (a second copy of the whole corpus), acknowledgements, references.
_BODY_END_RE = re.compile(
    r'^\s*#{1,6}\s+(?:Future\s+directions|Appendix\b.*|Box\s+\d+\b.*|References|'
    r'Abbreviations|Financial\s+support|Conflicts?\s+of\s+interest|'
    r'Authors.{0,3}\s+contributions|Acknowledgements|Supplementary\s+data)\s*:?\s*$',
    re.IGNORECASE)

# ── noise ───────────────────────────────────────────────────────────────────
_PAGE_RE = re.compile(r'(?m)^\s*<!--.*?-->\s*$')
_PAGE_LINE_RE = re.compile(r'^\s*<!--.*?-->\s*$')
_NONTEXT_RE = re.compile(r'(?m)^\s*NON-TEXT:.*$')
_IMG_RE = re.compile(r'!\[[^\]]*\]\([^)]*\)')
_CODEFENCE_RE = re.compile(r'```.*?```', re.DOTALL)
_FIGCAP_RE = re.compile(
    r'^(Figure|Fig\.|Table|Box|Central\s+Illustration|Supplementary)\s+\S+\s*[|.]',
    re.IGNORECASE)

# ── grade parsing ───────────────────────────────────────────────────────────
# "(LoE <1-5>[, <strength> recommendation][, [strong ]consensus])", always the
# last parenthetical of the sentence. Both trailing clauses are optional and the
# strength alternation must include "open" -- 30 tags in this file use it.
# A statement NEVER carries a strength clause; that absence is the signal.
_LOCAL_LOE_RE = re.compile(
    r'\(\s*LoE\s*(?P<loe>[1-5])'
    r'(?:\s*,\s*(?P<strength>strong|weak|open|conditional)\s+recommendations?)?'
    r'(?:\s*,\s*(?P<consensus>strong\s+consensus|consensus))?\s*\)',
    re.IGNORECASE)
_GRADING_SYSTEM = "EASL_LoE_Strength_Consensus"


def _parse_grade(text: str) -> tuple[str | None, str | None, str | None]:
    """Return (class_of_recommendation, evidence_grade, grade_raw) for a boxed item.

    Try the shared parser first and use the local fallback when it finds
    nothing. Statements leave class_of_recommendation unset.
    """
    m = grading.EASL_LOE_RE.search(text)
    if m:
        return m.group(2).lower(), f"LoE {m.group(1)}", m.group(0)

    m = _LOCAL_LOE_RE.search(text)
    if m:
        strength = m.group('strength')
        return (strength.lower() if strength else None), f"LoE {m.group('loe')}", m.group(0)
    return None, None, None


# ── text helpers ────────────────────────────────────────────────────────────
def _clean_prose(block: str) -> str:
    """Keep the substantive paragraphs of an evidence block: drop code fences,
    images, page markers, table rows and short figure/table captions."""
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


def _is_blank(line: str) -> bool:
    return not line.strip() or bool(_PAGE_LINE_RE.match(line))


def _next_content(lines: list[str], i: int, end: int) -> str | None:
    """The next line after i that is neither blank nor a page marker."""
    for k in range(i, end):
        if not _is_blank(lines[k]):
            return lines[k]
    return None


def _heading_opens_block(lines: list[str], i: int, end: int) -> bool:
    """Check whether the heading introduces the next question block.

    A question or box heading as the next content marks a new block. Prose
    marks a subsection of the current evidence. Use the next content because
    the converter's heading levels are inconsistent.
    """
    nxt = _next_content(lines, i + 1, end)
    if nxt is None:
        return True
    return bool(_BOX_RE.match(nxt) or _QUESTION_RE.match(nxt))


# ── body window ─────────────────────────────────────────────────────────────
def _body_window(lines: list[str]) -> tuple[int, int]:
    """Return the start and end line indices for the detailed body.

    From the first box, walk back past any box labels to the preceding section
    heading. End at the first back-matter heading. This skips the front summary,
    which restates the recommendations.
    """
    first_box = next((i for i, ln in enumerate(lines) if _BOX_RE.match(ln)), None)
    if first_box is None:
        return 0, len(lines)
    start = first_box
    for i in range(first_box - 1, -1, -1):
        if _HEAD_RE.match(lines[i]) and not _BOX_RE.match(lines[i]):
            start = i
            break
    end = next((i for i in range(start, len(lines)) if _BODY_END_RE.match(lines[i])),
               len(lines))
    return start, end


# ── block scanner ───────────────────────────────────────────────────────────
def _scan_blocks(lines: list[str], start: int, end: int) -> list[dict]:
    """Walk the body into question blocks:
        {question, line, section, boxes:[(kind, [item_text])], evidence:[(sub_heading, prose)]}
    """
    blocks: list[dict] = []
    section: str | None = None
    cur: dict | None = None
    i = start

    def open_block(line_no: int, question: str | None) -> dict:
        return {'question': question, 'line': line_no, 'section': section,
                'boxes': [], 'evidence': []}

    while i < end:
        line = lines[i]

        if _BOX_RE.match(line):
            kind = ('statement' if _BOX_RE.match(line).group('kind').lower().startswith('statement')
                    else 'recommendation')
            if cur is None:
                cur = open_block(i + 1, None)
            j, items = i + 1, []
            while j < end:
                if _is_blank(lines[j]):
                    j += 1
                    continue
                if _HEAD_RE.match(lines[j]):
                    break
                # The inverted block at line 1179 prints its question AFTER the
                # box heading; accept it while no bullet has been seen yet. If
                # the block already has boxes this question opens a NEW block --
                # without that, block 1129 absorbed 1179's four items and the
                # question was lost.
                if not items and _QUESTION_RE.match(lines[j]):
                    if cur['boxes']:
                        blocks.append(cur)
                        cur = open_block(i + 1, lines[j].strip())
                    elif not cur['question']:
                        cur['question'] = lines[j].strip()
                    j += 1
                    continue
                m = _BULLET_RE.match(lines[j])
                if not m:
                    break                      # first prose line closes the box
                items.append(m.group('text'))
                j += 1
            cur['boxes'].append((kind, items))

            # Evidence: to the next question, box heading, or block-opening
            # heading. Intervening sub-headings split it into one node each.
            sub_head, seg = None, []
            while j < end:
                if _QUESTION_RE.match(lines[j]) or _BOX_RE.match(lines[j]):
                    break
                if _HEAD_RE.match(lines[j]):
                    if _heading_opens_block(lines, j, end):
                        break
                    prose = _clean_prose("\n".join(seg))
                    if prose:
                        cur['evidence'].append((sub_head, prose))
                    sub_head, seg = _HEAD_RE.match(lines[j]).group('title'), []
                    j += 1
                    continue
                seg.append(lines[j])
                j += 1
            prose = _clean_prose("\n".join(seg))
            if prose:
                cur['evidence'].append((sub_head, prose))
            i = j
            continue

        if _QUESTION_RE.match(line):
            # A question closes the current block only once that block has boxes
            # otherwise it joins it, which is what pairs 335/337, 365/367, 594/596.
            if cur is not None and cur['boxes']:
                blocks.append(cur)
                cur = None
            if cur is None:
                cur = open_block(i + 1, line.strip())
            elif not cur['question']:
                cur['question'] = line.strip()
            i += 1
            continue

        m = _HEAD_RE.match(line)
        if m:
            section = m.group('title').strip()
            i += 1
            continue

        i += 1

    if cur is not None and cur['boxes']:
        blocks.append(cur)
    return blocks


# ── node construction ───────────────────────────────────────────────────────
def _make_parent(text: str, filename: str, section_title: str | None, rec_number: str | None,
                 node_kind: str, cor: str | None, grade: str | None,
                 grade_raw: str | None) -> dict:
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
            'evidence_grade': grade,
            'grade_raw': grade_raw,
            'grading_system': _GRADING_SYSTEM if grade_raw else None,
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
    start, end = _body_window(lines)
    blocks = _scan_blocks(lines, start, end)

    parents: list[dict] = []
    for n, block in enumerate(blocks, start=1):
        section = block['section']
        n_rec = n_stmt = 0
        for kind, items in block['boxes']:
            for item in items:
                cor, grade, raw = _parse_grade(item)
                if kind == 'statement':
                    n_stmt += 1
                    rec_number = f"Q{n}-S{n_stmt}"
                else:
                    n_rec += 1
                    rec_number = f"Q{n}-R{n_rec}"
                parents.append(_make_parent(item, filename, section, rec_number,
                                            "recommendation", cor, grade, raw))

        # One shared context node per evidence segment, at section level
        # (parent_id=None) sharing the block's section_title so the explorer
        # groups it with its recommendations. The question is prepended to the
        # first segment so it stays retrievable -- it is the only place the
        # clinical question survives into the graph.
        for pos, (sub_head, prose) in enumerate(block['evidence']):
            node_text = f"{sub_head}\n\n{prose}" if sub_head else prose
            if pos == 0 and block['question']:
                node_text = f"{block['question']}\n\n{node_text}"
            parents.append(_make_parent(node_text, filename, section, None,
                                        "practice_point", None, None, None))
    return parents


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
    parser = io_utils.build_arg_parser("EASL-EASD-EASO chunking pipeline")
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
