"""ESPE/ESE joint guidance chunking pipeline.

Extracts recommendation statements keyed by strength-bearing verbs ("recommend" /
"suggest") inside clinical guidance sections, mapping verb strength to normalized
grade metadata.

Usage:
    python -m pipelines.espe [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX, chunk_parent

ORGANIZATION = "ESPE_ESE"
TEMPLATE = "espe"
GRADING_SYSTEM = "ESPE_ESE_verb"

PP_MIN_CHARS = 120      # below this a narrative segment is a stub, not context


# ── body scope ──────────────────────────────────────────────────────────────
# Three disjoint spans, each running from one heading to another. Everything
# else -- title, authors, affiliations, abstract, Introduction, Methods,
# Conclusion, Acknowledgments -- produces no node. Methods matters most: it
# contains the two legend bullets, which are themselves "We recommend:" /
# "We suggest:" lines and the one false-positive trap in the document.
_SPANS = (
    # (opening heading,   closing heading,   emits recommendations)
    (r'Preamble\b',       r'Introduction\b', False),
    (r'Results\b',        r'Guidance\s*$',   False),
    (r'Guidance\s*$',     r'Conclusion\b',   True),
)

_HEADING_RE = re.compile(r'^(#{1,6})\s+(.+?)\s*$')

# Layout that never becomes a node: pipe tables, page-break comments, images,
# LaTeX-only lines (table footnotes), and figure/table captions.
_NOISE_RE = re.compile(r'^\s*(?:\||<!--|\$|!\[|(?:Figure|Table)\s+\d)')

# The grading legend's own two bullets. They are the only bulleted lines in the
# file, so matching them exactly is enough to keep them out of the corpus.
_LEGEND_RE = re.compile(r'^\s*[-*•]\s+We\s+(?:recommend|suggest)\s*:')


def _heading_re(pattern: str) -> re.Pattern:
    return re.compile(rf'(?m)^#{{1,6}}\s+{pattern}', re.IGNORECASE)


def _span(text: str, start_pat: str, end_pat: str) -> tuple[int, int] | None:
    """Character span from one heading to the next, inclusive of the opening
    heading (which supplies the span's initial section title)."""
    start = _heading_re(start_pat).search(text)
    if not start:
        return None
    end = _heading_re(end_pat).search(text, start.end())
    return start.start(), end.start() if end else len(text)


# ── paragraph model ─────────────────────────────────────────────────────────
def _typed_paragraphs(span_text: str) -> list[tuple[str, str]]:
    """Blank-line-separated blocks tagged heading / noise / prose.

    Prose has its internal line breaks collapsed to single spaces, which
    reflows the column-shredded passages. Grounding is measured on `[a-z0-9]+`
    5-grams, so whitespace changes do not move containment.
    """
    out: list[tuple[str, str]] = []
    for block in re.split(r'\n\s*\n', span_text):
        b = block.strip()
        if not b:
            continue
        if '\n' not in b:
            m = _HEADING_RE.match(b)
            if m:
                out.append(('heading', m.group(2).strip()))
                continue
        if _NOISE_RE.match(b) or _LEGEND_RE.match(b):
            out.append(('noise', b))
            continue
        out.append(('prose', ' '.join(b.split())))
    return out


_TERM_RE = re.compile(r'[.!?:;”")\]]\s*$')


def _needs_continuation(prose: str) -> bool:
    return not _TERM_RE.search(prose)


def _join(a: str, b: str) -> str:
    """Rejoin a broken paragraph. A trailing hyphen is a hard line-break
    hyphenation, so the halves close up and the hyphen stays: `psycho-` +
    `social` -> `psycho-social`, which still tokenises as `psycho`, `social`
    exactly as the source does. Healing it to `psychosocial` would read better
    and silently break containment for that node."""
    return a + b if a.endswith('-') else f"{a} {b}"


# ── statements ──────────────────────────────────────────────────────────────
# Allow up to two words between "we" and the strength verb. A lowercase
# "we" can start the phrase mid-sentence.
_STRENGTH_RE = re.compile(r'\b[Ww]e\s+(?:\w+\s+){0,2}?(recommend|suggest)\b')

# A strength verb under a concessive is a qualifier on recommendations already
# made, not a new one.
_CAVEAT_RE = re.compile(r'^\s*(?:While|Whilst|Although|Though)\b', re.IGNORECASE)

_SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z(“"])')
_ABBREV_TAIL_RE = re.compile(r'\b(?:et al|e\.g|i\.e|vs|cf|Dr|Prof|Fig|No|approx)\.$')

# (class_of_recommendation, evidence_grade) per verb.
#
# The class keeps this org's own label rather than being flattened to
# strong/conditional, following ish.py, whose ESSENTIAL/OPTIMAL tiers likewise
# live in class_of_recommendation: the tier is only meaningful next to the
# guideline that defined it, and a downstream reader can see at a glance that
# the strength was read from a verb rather than a printed grade.
#
# The evidence tier is the legend's own definition of what each verb rests on:
#   recommend -> moderate-quality evidence (expert consensus, low-quality RCTs,
#                large cohort studies, or a synthesis of these)
#   suggest   -> expert opinion, small cohort or case-control studies, usual
#                clinical practice, descriptive case series
_STRENGTH = {'recommend': ('ESPE_Recommend', 'moderate'),
             'suggest': ('ESPE_Suggest', 'low')}


def _split_sentences(prose: str) -> list[str]:
    parts = _SENT_SPLIT_RE.split(prose)
    out: list[str] = []
    for p in parts:
        if out and _ABBREV_TAIL_RE.search(out[-1]):
            out[-1] = f"{out[-1]} {p}"
        else:
            out.append(p)
    return out


def _owner(sentence: str) -> re.Match | None:
    """The strength verb that makes this sentence a recommendation, if any."""
    if _CAVEAT_RE.match(sentence):
        return None
    return _STRENGTH_RE.search(sentence)


def _statements(prose: str) -> list[tuple[str, re.Match]]:
    """Split the paragraph into recommendation statements.

    Group every sentence once when the paragraph has a recognized strength
    verb. Return [] when it has none, leaving the paragraph as context.
    """
    sents = _split_sentences(prose)
    owners = [(i, m) for i, s in enumerate(sents) if (m := _owner(s))]
    if not owners:
        return []

    out: list[tuple[str, re.Match]] = []
    for k, (idx, match) in enumerate(owners):
        start = 0 if k == 0 else idx                       # lead-in joins the first only
        end = owners[k + 1][0] if k + 1 < len(owners) else len(sents)
        out.append((' '.join(sents[start:end]).strip(), match))
    return out


def _grade(match: re.Match) -> tuple[str | None, str | None, str | None, str | None]:
    cor, evidence = _STRENGTH[match.group(1).lower()]
    return cor, evidence, ' '.join(match.group(0).split()), GRADING_SYSTEM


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


def _emit_span(span_text: str, filename: str, emits_recs: bool) -> list[dict]:
    """Emit recommendations and context in source order.

    Context shares section_title with its recommendations. The corpus explorer
    uses file order to render them together. Recommendation numbers use
    {domain}.{n} and restart in each of the eleven domains.
    """
    nodes: list[dict] = []
    section: str | None = None
    domain = 0
    rec_no = 0
    first_heading = True
    pending: str | None = None

    def flush() -> None:
        nonlocal pending, rec_no
        if pending is None:
            return
        prose, pending = pending, None
        statements = _statements(prose) if emits_recs else []
        if statements:
            for statement, match in statements:
                rec_no += 1
                nodes.append(_node('parent', statement,
                                   _metadata(filename, section, f"{domain}.{rec_no}",
                                             'recommendation', _grade(match), statement)))
        elif len(prose) >= PP_MIN_CHARS:
            nodes.append(_node('parent', prose,
                               _metadata(filename, section, None, 'practice_point',
                                         (None, None, None, None), prose)))

    for kind, payload in _typed_paragraphs(span_text):
        if kind == 'noise':
            continue        # keeps `pending` alive so a paragraph can cross a table
        if kind == 'heading':
            flush()
            if not first_heading:
                domain += 1
            first_heading = False
            section = payload
            rec_no = 0
            continue
        if pending is not None and _needs_continuation(pending) and payload[:1].islower():
            pending = _join(pending, payload)
        else:
            flush()
            pending = payload
    flush()
    return nodes


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    nodes: list[dict] = []
    for start_pat, end_pat, emits_recs in _SPANS:
        span = _span(text, start_pat, end_pat)
        if span is None:
            continue
        nodes.extend(_emit_span(text[span[0]:span[1]], filename, emits_recs))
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
    parser = io_utils.build_arg_parser("ESPE / ESE joint guidance chunking pipeline")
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
