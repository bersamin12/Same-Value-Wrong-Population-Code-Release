"""AHA/ACC Expert Consensus Decision Pathway (ECDP) chunking pipeline.

Extracts guidance pathways, tables, and structured recommendation sections into
parent/child nodes with shared section metadata.

Usage:
    python -m pipelines.aha_acc_ecdp [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import chunk_parent
from pipelines.aha_acc_table import build_parent_nodes as build_table_parent_nodes

ORGANIZATION = "AHA/ACC"
TEMPLATE = "aha_acc_ecdp"

_MERMAID_BLOCK_RE = re.compile(r'```mermaid\n(.*?)\n```', re.DOTALL)
_NODE_LABEL_RE = re.compile(r'\["([^"]*)"\]')
_CLASS_TAG_RE = re.compile(r'\(Class\s+(I|IIa|IIb|III)(?::\s*([^)]+))?\)', re.IGNORECASE)
_PAGE_COMMENT_RE = re.compile(r'^<!--\s*page\s+\d+\s*-->$', re.IGNORECASE)


def _clean_label(label: str) -> str:
    text = label.replace('<br/>', ' ').replace('<br>', ' ')
    text = re.sub(r'\*\*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _find_preceding_title(text: str, block_start: int) -> str:
    """Same "nearest non-blank preceding line" lookup as esc.py."""
    preceding = text[:block_start]
    lines = preceding.splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if _PAGE_COMMENT_RE.match(stripped):
            continue
        return stripped.lstrip('#').strip()
    return "Decision Pathway Figure"


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    parents = []

    for fig_index, block_m in enumerate(_MERMAID_BLOCK_RE.finditer(text), start=1):
        title = _find_preceding_title(text, block_m.start())
        block_text = block_m.group(1)

        item_index = 0
        for label_m in _NODE_LABEL_RE.finditer(block_text):
            raw_label = label_m.group(1)
            class_m = _CLASS_TAG_RE.search(raw_label)
            if not class_m:
                continue
            item_index += 1
            roman, suffix = class_m.group(1), class_m.group(2)
            cor = roman if not suffix else f"{roman}: {suffix.strip()}"
            clean_text = _clean_label(raw_label)
            rec_number = f"Fig{fig_index}-{item_index}"

            parents.append({
                'node_id': str(uuid.uuid4()),
                'node_type': 'parent',
                'text': clean_text,
                'metadata': {
                    'source_document': filename,
                    'organization': ORGANIZATION,
                    'template': TEMPLATE,
                    'section_title': title,
                    'rec_number': rec_number,
                    'node_kind': 'recommendation',
                    'class_of_recommendation': cor,
                    'evidence_grade': None,
                    'grade_raw': class_m.group(0),
                    'grading_system': 'ACC_AHA_COR_LOE',
                    'char_count': len(clean_text),
                    'token_count': None,
                    'parent_id': None,
                    'chunk_index': None,
                    'oversized': None,
                    'dedup_status': 'n/a',
                }
            })

    # A handful of ECDP documents may also carry ordinary COR/LOE tables
    # alongside their flowcharts -- reuse aha_acc_table's table extraction
    # for those rather than reimplementing it.
    parents.extend(build_table_parent_nodes(text, filename))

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
    parser = io_utils.build_arg_parser("AHA/ACC ECDP chunking pipeline")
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
