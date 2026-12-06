"""ACE Singapore (Agency for Care Effectiveness) chunking pipeline.

Splits guideline markdown into numbered recommendation units, captures surrounding
clinical narrative as context nodes, and excludes supplementary tables and back matter.

Usage:
    python -m pipelines.ace_singapore [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import chunk_parent

ORGANIZATION = "ACE_SG"
TEMPLATE = "ace_singapore"

# Splits on: (1) numbered Recommendations, (2) supplementary tables,
# (3) Expert group, (4) About the Agency, (5) References, (6) Useful resources.
# Heading levels vary across ACE guidelines (# vs ##) -- #{1,6} handles both.
#
# The 4th Recommendation-heading variant (bare "Recommendation N" alone on
# its own line, no "#"/"**" markup) covers documents that emit bare headings
# where the PDF->Markdown conversion dropped heading formatting for most of
# its recommendations. It's line-anchored to the full line
# (`^Recommendation\s+\d+\s*$`) specifically so it doesn't false-match
# in-text cross-references like "(see Recommendation 4 on page 7)", which
# are always embedded mid-sentence rather than alone on a line.
PARENT_SPLIT_PATTERN = re.compile(
    r'(?m)^(?='
    r'(?:#{1,6}\s+Recommendation\s+\d+|\*\*Recommendation\s+\d+[:\*]|Recommendation\s+\d+\s*$)'
    r'|#{1,6}\s+Table\s+S\d+'
    r'|#{1,6}\s+Expert\s+(?:group|panel|committee)'
    r'|#{1,6}\s+About\s+(?:the\s+Agency|ACE)'
    r'|#{1,6}\s+References?\s*$'
    r'|#{1,6}\s+Useful\s+resources\s*$'
    r')',
    re.MULTILINE | re.IGNORECASE,
)

TITLE_EXTRACT = re.compile(
    r'(?:#{1,6}\s+)?(?:\*{1,2})?(Recommendation\s+\d+)',
    re.IGNORECASE,
)

_APPENDIX_START = re.compile(
    r'^(?:#{1,6}\s+Table\s+S\d+'
    r'|#{1,6}\s+Expert\s+(?:group|panel|committee)'
    r'|#{1,6}\s+About\s+(?:the\s+Agency|ACE)'
    r'|#{1,6}\s+References?\s*$'
    r'|#{1,6}\s+Useful\s+resources\s*$)',
    re.MULTILINE | re.IGNORECASE,
)


def extract_section_title(text: str) -> tuple[str, str | None, str]:
    """Return (section_title, rec_number, node_kind) from the opening of a split chunk."""
    first_200 = text[:200]

    rec_match = TITLE_EXTRACT.search(first_200)
    if rec_match:
        title = rec_match.group(1).strip()
        rec_number = re.search(r'\d+', title).group()
        return title, rec_number, "recommendation"

    if _APPENDIX_START.search(first_200):
        heading_match = re.search(r'^#{1,6}\s+(.+)', first_200, re.MULTILINE)
        if heading_match:
            return heading_match.group(1).strip(), None, "appendix"

    return "Front Matter & Assessment", None, "front_matter"


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    chunks = re.split(PARENT_SPLIT_PATTERN, text)
    parents = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        section_title, rec_number, node_kind = extract_section_title(chunk)
        node_id = str(uuid.uuid4())
        parents.append({
            'node_id': node_id,
            'node_type': 'parent',
            'text': chunk,
            'metadata': {
                'source_document': filename,
                'organization': ORGANIZATION,
                'template': TEMPLATE,
                'section_title': section_title,
                'rec_number': rec_number,
                'node_kind': node_kind,
                'class_of_recommendation': None,
                'evidence_grade': None,
                'grade_raw': None,
                'grading_system': None,
                'char_count': len(chunk),
                'token_count': None,  # filled below once encoder is available
                'parent_id': None,
                'chunk_index': None,
                'oversized': None,
                'dedup_status': 'n/a',
            }
        })
    return parents


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)
    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for parent in parent_nodes:
        all_nodes.append(parent)
        all_nodes.extend(chunk_parent(parent, encoder))
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("ACE Singapore chunking pipeline")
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
