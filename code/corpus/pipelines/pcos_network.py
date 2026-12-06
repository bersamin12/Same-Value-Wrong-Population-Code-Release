"""PCOS Network international evidence-based guideline chunking pipeline.

Parses structured recommendation tables (No. | Type | Recommendation | Grade/quality)
into atomic EBR/CR/PP parent nodes and decodes Unicode strength/certainty grade glyphs.

Usage:
    python -m pipelines.pcos_network [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from pipelines.common import io_utils, tokens
from pipelines.common.chunker import CHUNK_MAX
from pipelines.common.grading import parse_pcos_grade

ORGANIZATION = "PCOS_Network"
TEMPLATE = "pcos_network"

_TYPE_CODES = {"EBR", "CR", "PP"}
# An untyped row (Type cell empty / not a code) is a section-title row; adopt its
# text as the running section_title only when it is short enough to be a heading
# (guards against a rare OCR-mangled full-sentence row landing in this branch).
_HEADING_MAXLEN = 80
# A row that DOES carry a type code but has an empty grade cell AND very short
# text is a mislabeled sub-heading (e.g. "| 3.1 | EBR | Effectiveness of
# lifestyle interventions |  |", whose real recs are 3.1.1/3.1.2 below it), not a
# recommendation. Genuine ungraded recs (3.4.3, 4.7.1, ...) are full sentences.
_TYPED_HEADING_MAXLEN = 60

_SEP_CELL_RE = re.compile(r':?-{2,}:?')


def _split_row(line: str) -> list[str] | None:
    """A markdown pipe-table row -> list of stripped cell strings, else None."""
    s = line.strip()
    if not s.startswith("|"):
        return None
    return [c.strip() for c in s.strip("|").split("|")]


def _is_separator(cells: list[str]) -> bool:
    non_empty = [c for c in cells if c]
    return bool(non_empty) and all(_SEP_CELL_RE.fullmatch(c) for c in non_empty)


def _is_header(no: str, typ: str) -> bool:
    return no.lower().rstrip(".") == "no" and typ.lower() == "type"


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    nodes: list[dict] = []
    section_title: str | None = None

    for line in text.splitlines():
        cells = _split_row(line)
        if not cells or len(cells) < 4:
            continue
        if _is_separator(cells):
            continue

        # No | Type | Recommendation | Grade. If a recommendation cell itself
        # contained a stray pipe (rare), the grade is still the LAST cell and the
        # recommendation is everything between.
        no, typ = cells[0], cells[1]
        grade = cells[-1]
        rec = " ".join(cells[2:-1]).strip()

        if _is_header(no, typ):
            continue

        typ_code = typ.upper() if typ.upper() in _TYPE_CODES else None
        if typ_code is None:
            # Section / subsection title row -> update running context, no node.
            if rec and len(rec) <= _HEADING_MAXLEN:
                section_title = rec
            continue

        _, _, grade_raw = parse_pcos_grade(grade) if grade else (None, None, None)
        if grade_raw is None and len(rec) < _TYPED_HEADING_MAXLEN:
            # Mislabeled sub-heading carrying a stray type code.
            section_title = rec
            continue

        node_kind = "practice_point" if typ_code == "PP" else "recommendation"
        if grade_raw is not None:
            cor, evidence, _raw = parse_pcos_grade(grade)
            grading_system = "PCOS_ADAPTED_GRADE"
        else:
            cor = evidence = grade_raw = grading_system = None

        nodes.append({
            "node_id": str(uuid.uuid4()),
            "node_type": "parent",
            "text": rec,
            "metadata": {
                "source_document": filename,
                "organization": ORGANIZATION,
                "template": TEMPLATE,
                "section_title": section_title,
                "rec_number": no or None,
                "node_kind": node_kind,
                "class_of_recommendation": cor,
                "evidence_grade": evidence,
                "grade_raw": grade_raw,
                "grading_system": grading_system,
                "char_count": len(rec),
                "token_count": None,
                "parent_id": None,
                "chunk_index": None,
                "oversized": None,
                "dedup_status": "n/a",
            },
        })

    return nodes


def process_file(path: Path, encoder) -> list[dict]:
    raw_text = path.read_text(encoding="utf-8")
    parent_nodes = build_parent_nodes(raw_text, path.name)
    # Every node is an atomic recommendation / practice point kept WHOLE -- no
    # token-chunking (mirrors esc.py context nodes / asn_khg.py). Flag oversized
    # nodes for audit visibility rather than splitting them into a lone child.
    for p in parent_nodes:
        tc = tokens.count_tokens(p["text"], encoder)
        p["metadata"]["token_count"] = tc
        p["metadata"]["oversized"] = tc > CHUNK_MAX
    return parent_nodes


def main():
    parser = io_utils.build_arg_parser("PCOS_Network Table-4 recommendation pipeline")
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
