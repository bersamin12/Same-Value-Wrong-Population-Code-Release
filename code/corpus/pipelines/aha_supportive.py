"""Parse legacy AHA/ACC tables with alternating recommendation and support rows.

Use the shared pre-modular helpers to emit recommendation parents and link
their supporting text.

Usage:
    python -m pipelines.aha_supportive [--manifest ...] [--out-dir ...] [--files ...] [--dry-run] [--limit N]
"""
from __future__ import annotations

from pipelines.common import aha_premodular_common as C

ORGANIZATION = "AHA/ACC"
TEMPLATE = "aha_supportive"


def build_parent_nodes(text: str, filename: str) -> list[dict]:
    parents: list[dict] = []
    for header_start, header_cells, data_rows in C.iter_tables(text):
        cls = C.classify_header(header_cells)
        if cls is None:
            continue
        section = C.section_for(text, header_start) or "Recommendations"
        cor_i, loe_i, rec_i, ncols = cls['cor_idx'], cls['loe_idx'], cls['rec_idx'], cls['ncols']
        last_rec: dict | None = None
        for row in data_rows:
            if len(row) < ncols:
                continue
            cor_cell, loe_cell, rec_cell = row[cor_i], row[loe_i], row[rec_i]
            # A category / value banner row repeats identical text across cells.
            if cor_cell == loe_cell == rec_cell.strip() and not C.is_valid_cor(cor_cell):
                continue
            if C.is_valid_cor(cor_cell):
                # real recommendation row
                m = C.ORDINAL_RE.match(rec_cell)
                ordinal = m.group(1) if m else None
                rec_number = ordinal if ordinal else f"pos{len(parents) + 1}"
                node = C.make_rec_node(
                    filename, TEMPLATE, section=section, rec_number=rec_number,
                    text=rec_cell, cor=C.normalize_cor(cor_cell), loe=C.clean_loe(loe_cell),
                    grade_raw=f"COR {cor_cell} / LOE {loe_cell}",
                )
                parents.append(node)
                last_rec = node
            else:
                # supportive / rationale row -> practice_point on the preceding rec.
                # Guard: the rationale layout has cor==loe (both a ref pointer or blank)
                # a stray malformed row without a preceding rec is dropped.
                prose = rec_cell.strip()
                is_rationale = (cor_cell.strip() == loe_cell.strip()) or not cor_cell.strip()
                if prose and last_rec is not None and is_rationale:
                    prior = last_rec.get('_supportive')
                    last_rec['_supportive'] = f"{prior}\n\n{prose}" if prior else prose
    return parents


def process_file(path, encoder):
    return C.process_file(path, encoder, TEMPLATE, build_parent_nodes)


def main():
    C.run_main("AHA/ACC pre-modular SUPPORTIVE (alternating-row) pipeline", TEMPLATE, build_parent_nodes)


if __name__ == "__main__":
    main()
