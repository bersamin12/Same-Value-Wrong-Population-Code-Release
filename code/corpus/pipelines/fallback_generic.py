"""Generic section-level fallback chunking pipeline.

Splits documents without a dedicated per-organisation parser along markdown heading
boundaries into token-bounded parent/child nodes.

Usage:
    python -m pipelines.fallback_generic [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import uuid
from pathlib import Path

from pipelines.common import grading, io_utils, tokens
from pipelines.common.chunker import chunk_parent
from pipelines.common.section_split import split_by_heading

TEMPLATE = "fallback_generic"


def build_parent_nodes(text: str, filename: str, organization: str) -> list[dict]:
    parents = []
    for section in split_by_heading(text):
        chunk = text[section['start']:section['end']].strip()
        if not chunk:
            continue

        cor, grade, grade_raw, grading_system = grading.parse_generic_grade(chunk[:1500])

        parents.append({
            'node_id': str(uuid.uuid4()),
            'node_type': 'parent',
            'text': chunk,
            'metadata': {
                'source_document': filename,
                'organization': organization,
                'template': TEMPLATE,
                'section_title': section['title'],
                'rec_number': None,
                'node_kind': section['node_kind'],
                'class_of_recommendation': cor,
                'evidence_grade': grade,
                'grade_raw': grade_raw,
                'grading_system': grading_system,
                'char_count': len(chunk),
                'token_count': None,
                'parent_id': None,
                'chunk_index': None,
                'oversized': None,
                'dedup_status': 'n/a',
            }
        })
    return parents


def process_file(path: Path, encoder, organization: str) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name, organization)
    for p in parent_nodes:
        p['metadata']['token_count'] = tokens.count_tokens(p['text'], encoder)

    all_nodes: list[dict] = []
    for parent in parent_nodes:
        all_nodes.append(parent)
        all_nodes.extend(chunk_parent(parent, encoder))
    return all_nodes


def main():
    parser = io_utils.build_arg_parser("Generic fallback section-based chunking pipeline")
    args = parser.parse_args()

    manifest_df = io_utils.load_manifest(args.manifest)
    files = io_utils.discover_files(manifest_df, TEMPLATE, io_utils.CORPUS_ROOT, args.files, args.limit)
    org_by_filename = dict(zip(manifest_df['filename'], manifest_df['organization']))
    encoder = tokens.get_encoder()

    print(f"Processing {len(files)} {TEMPLATE} files...")
    for path in files:
        organization = org_by_filename.get(path.name, "UNKNOWN")
        nodes = process_file(path, encoder, organization)
        if args.dry_run:
            io_utils.print_dry_run_summary(path, nodes)
        else:
            out_path = io_utils.export_nodes(nodes, path, args.out_dir)
            print(f"  {path.name} -> {out_path.name} ({len(nodes)} nodes)")


if __name__ == "__main__":
    main()
